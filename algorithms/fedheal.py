import torch
import copy
import numpy as np
from algorithms.client import local_train_net
from disco import *
from utils.utils import *

def fedheal_alg(
    args,
    n_comm_rounds,
    nets,
    global_model,
    party_list_rounds,
    net_dataidx_map,
    train_local_dls,
    test_dl,
    traindata_cls_counts,
    moment_v,
    device,
    global_dist,
    logger,
):
    best_test_acc = 0
    record_test_acc_list = []

    increase_history = {}
    client_counts = {}

    prev_client_weights = {}
    prev_delta_weights = {}

    for round in range(n_comm_rounds):
        logger.info("in comm round:" + str(round))
        print("In communication round:" + str(round))
        
        torch.cuda.empty_cache()
        
        party_list_this_round = party_list_rounds[round]
        if args.sample_num < args.n_parties:
            print(f"Clients this round : {party_list_this_round}")

        global_w = global_model.state_dict()
        if args.server_momentum:
            old_w = copy.deepcopy(global_model.state_dict())

        nets_this_round = {k: nets[k] for k in party_list_this_round}
        for net in nets_this_round.values():
            net.load_state_dict(global_w)
            
        local_train_net(nets_this_round, args, train_dl=train_local_dls, global_model=global_model, logger=logger)

        # Aggregation weight calculation
        total_data_points = sum([len(net_dataidx_map[r]) for r in party_list_this_round])
        fed_avg_freqs = [len(net_dataidx_map[r]) / total_data_points for r in party_list_this_round]
        if round == 0 or args.sample_num < args.n_parties:
            print(f"Dataset size weight : {fed_avg_freqs}")

        if args.disco:  # Discrepancy-aware collaboration
            distribution_difference = get_distribution_difference(
                traindata_cls_counts,
                participation_clients=party_list_this_round,
                metric=args.measure_difference,
                hypo_distribution=global_dist,
            )
            # print(len(fed_avg_freqs), distribution_difference.shape)
            fed_avg_freqs = disco_weight_adjusting(fed_avg_freqs, distribution_difference, args.disco_a, args.disco_b)
            if round == 0 or args.sample_num < args.n_parties:
                print(
                    f"Distribution_difference : {distribution_difference}\nDisco Aggregation Weights : {fed_avg_freqs}"
                )

        base_weights_map = {pid: freq for pid, freq in zip(party_list_this_round, fed_avg_freqs)}

        client_updates_cpu = {}      
        client_masks_cpu = {}        
        client_distances = {}   

        # Model aggregation fedheal
        for pid, net in nets_this_round.items():
            local_w = net.state_dict()

            if pid not in increase_history:
                increase_history[pid] = {k: torch.zeros_like(v, device='cpu') for k, v in global_w.items()}
                client_counts[pid] = 0
            
            cnt = client_counts[pid]

            update_dict_cpu = {}
            mask_dict_cpu = {}
            dist_sq_accum = 0.0
            
            for key in global_w:
                gw_param = global_w[key].to(device)
                lw_param = local_w[key].to(device)
                
                raw_update = lw_param - gw_param
                is_increase = (raw_update >= 0).float()
                
                prev_hist = increase_history[pid][key].to(device)
                
                new_hist = (prev_hist * cnt + is_increase) / (cnt + 1)
                
                increase_history[pid][key] = new_hist.cpu()
                
                puc = torch.where(raw_update >= 0, new_hist, 1.0 - new_hist)
                mask = (puc >= args.tau).float()
                
                masked_update = raw_update * mask
                
                mask_dict_cpu[key] = mask.cpu()
                update_dict_cpu[key] = masked_update.cpu()
                
                dist_sq_accum += torch.sum(masked_update ** 2).item()
            
            client_counts[pid] += 1
            
            client_updates_cpu[pid] = update_dict_cpu
            client_masks_cpu[pid] = mask_dict_cpu
            client_distances[pid] = dist_sq_accum
            
            del local_w

        torch.cuda.empty_cache()

        total_dist = sum(client_distances.values())
        if total_dist == 0: total_dist = 1e-6
        
        adjusted_weights = {} 
        temp_weights_sum = 0
        
        for pid in party_list_this_round:
            p_prev = prev_client_weights.get(pid, base_weights_map[pid])
            delta_prev = prev_delta_weights.get(pid, 0.0)
            
            d_ratio = client_distances[pid] / total_dist
            delta_new = (1 - args.moment_beta) * delta_prev + args.moment_beta * d_ratio
            
            p_new_raw = p_prev + delta_new
            
            prev_delta_weights[pid] = delta_new
            adjusted_weights[pid] = p_new_raw
            temp_weights_sum += p_new_raw
            
        final_client_weights = {}
        for pid in party_list_this_round:
            final_client_weights[pid] = adjusted_weights[pid] / temp_weights_sum
            prev_client_weights[pid] = final_client_weights[pid] 
            
        if round == 0:
            print(f"FedHEAL Initialized. Tau={args.tau}, Beta={args.moment_beta}")
            
        numerator_accum = {
            k: torch.zeros_like(global_w[k], dtype=torch.float32, device=device) 
            for k in global_w
        }
        denominator_accum = {
            k: torch.zeros_like(global_w[k], dtype=torch.float32, device=device) 
            for k in global_w
        }

        for pid in client_updates_cpu:
            p_m = final_client_weights[pid]
            for key in global_w:
                mask_gpu = client_masks_cpu[pid][key].to(device)
                update_gpu = client_updates_cpu[pid][key].to(device)
                
                numerator_accum[key] += update_gpu * p_m
                denominator_accum[key] += mask_gpu * p_m

        del client_updates_cpu
        del client_masks_cpu

        for key in global_w:
            denom = denominator_accum[key]
            denom = torch.where(denom == 0, torch.ones_like(denom), denom)
            
            aggregated_update = numerator_accum[key] / denom
            
            if args.alg == "fedavg-dp":
                 aggregated_update += gaussian_noise(aggregated_update.shape, args, aggregated_update.device)
            
            if global_w[key].dtype == torch.long:
                new_val = global_w[key].to(device).float() + aggregated_update
                global_w[key] = new_val.long().cpu() 
            else:
                global_w[key] = (global_w[key].to(device) + aggregated_update).cpu()

        if args.server_momentum:
            delta_w = copy.deepcopy(global_w)
            for key in delta_w:
                old_param = old_w[key].to(device)
                new_param = global_w[key].to(device)
                moment_param = moment_v[key].to(device)
                
                diff = old_param - new_param
                updated_moment = args.server_momentum * moment_param + (1 - args.server_momentum) * diff
                
                moment_v[key] = updated_moment.cpu() # 
                global_w[key] = (old_param - updated_moment).cpu()

        global_model.load_state_dict(global_w)
        global_model.cuda() 

        # Test
        test_acc, conf_matrix, _ = compute_accuracy(global_model, test_dl, get_confusion_matrix=True, device=device)
        record_test_acc_list.append(test_acc)
        
        global_model.to("cpu")
        
        torch.cuda.empty_cache()

        if best_test_acc < test_acc:
            best_test_acc = test_acc
            logger.info("New Best best test acc:%f" % test_acc)
        logger.info(">> Global Model Test accuracy: %f" % test_acc)
        logger.info(">> Global Model Best accuracy: %f" % best_test_acc)
        print(">> Global Model Test accuracy: %f, Best: %f" % (test_acc, best_test_acc))

        mkdirs(args.modeldir + "fedavg/")
        if args.save_model:
            torch.save(
                global_model.state_dict(), args.modeldir + "fedavg/" + "globalmodel" + args.log_file_name + ".pth"
            )

        if args.use_wandb:
            import wandb

            wandb.log({"test_acc": test_acc, "best_test_acc": best_test_acc})
            
    return record_test_acc_list, best_test_acc