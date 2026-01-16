from algorithms.client import local_train_net
from utils.utils import *
from collections import OrderedDict

def normalize(x, dim=0):
    min_values, _ = torch.min(x, dim=dim, keepdim=True)
    max_values, _ = torch.max(x, dim=dim, keepdim=True)
    y = (x - min_values) / (max_values - min_values)
    return y

def clamp(x, min_ratio=0, max_ratio=0):
    
    if len(x.size()) == 1:  
        d = x.size(0)
        sorted_x, _ = torch.sort(x)
        min = sorted_x[int(d * min_ratio)]
        max = sorted_x[int(d * (1 - max_ratio) - 1)]
    else:  
        d = x.size(1)
        sorted_x, _ = torch.sort(x, dim=1)
        min = sorted_x[:, int(d * min_ratio)].unsqueeze(1)
        max = sorted_x[:, int(d * (1 - max_ratio) - 1)].unsqueeze(1)

    clamped_x = torch.clamp(x, min, max)

    return clamped_x

def state_dict_to_vector(state_dict, remove_keys=[]):
    shared_state_dict = copy.deepcopy(state_dict)
    for key in remove_keys:
        if key in shared_state_dict:
            del shared_state_dict[key]
    sorted_shared_state_dict = OrderedDict(sorted(shared_state_dict.items()))
    return torch.nn.utils.parameters_to_vector([value.reshape(-1) for key, value in sorted_shared_state_dict.items()])

def vector_to_state_dict(vector, state_dict, remove_keys=[]):
    # create a reference dict to define the order of the vector
    reference_dict = copy.deepcopy(state_dict)
    for key in remove_keys:
        if key in reference_dict:
            del reference_dict[key]
    sorted_reference_dict = OrderedDict(sorted(reference_dict.items()))

    # create a shared state dict using the refence dict
    torch.nn.utils.vector_to_parameters(vector, sorted_reference_dict.values())

    # add back the encoder and decoder embedding weights.
    if "transformer.shared.weight" in sorted_reference_dict:
        for key in remove_keys:
            sorted_reference_dict[key] = sorted_reference_dict["transformer.shared.weight"]
    return sorted_reference_dict

def collect_tv_flat_checks(nets, ptm_model, remove_keys=[]):
    all_checks = []

    flat_ptm = state_dict_to_vector(ptm_model, remove_keys)

    for net in nets.values():
        state_dict = net.state_dict()
        flat_params = state_dict_to_vector(state_dict, remove_keys)
        tv_flat_check = flat_params - flat_ptm
        all_checks.append(tv_flat_check)

    tv_flat_checks = torch.stack(all_checks)
    return tv_flat_checks

def developing_alg(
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
    best_test_acc = 0.0
    record_test_acc_list = []

    def _get_bn_stat_keys(state_dict_keys):
        bn_keys = [
            k
            for k in state_dict_keys
            if (k.endswith("running_mean") or k.endswith("running_var") or k.endswith("num_batches_tracked"))
        ]
        return set(bn_keys)

    def _fedavg_bn_stats(nets_this_round, fed_avg_freqs, template_sd, bn_stat_keys):
        if not bn_stat_keys:
            return {}
        avg = {}
        for k in bn_stat_keys:
            acc = None
            for w_idx, net in enumerate(nets_this_round.values()):
                sd = net.state_dict()
                v = sd[k].float()
                w = fed_avg_freqs[w_idx]
                acc = (v * w) if acc is None else (acc + v * w)
            avg[k] = acc.to(dtype=template_sd[k].dtype, device=template_sd[k].device)
        return avg

    for global_round in range(n_comm_rounds):
        logger.info("in comm global_round:" + str(global_round))
        print("In communication global_round:" + str(global_round))

        party_list_this_round = party_list_rounds[global_round]
        if args.sample_num < args.n_parties:
            print(f"Clients this global_round : {party_list_this_round}")

        with torch.no_grad():
            global_w = global_model.state_dict()
            nets_this_round = {k: nets[k] for k in party_list_this_round}
            for net in nets_this_round.values():
                net.load_state_dict(global_w)

        local_train_net(
            nets_this_round,
            args,
            train_dl=train_local_dls,
            global_model=global_model,
            logger=logger,
        )

        total_data_points = sum(len(net_dataidx_map[r]) for r in party_list_this_round)
        fed_avg_freqs = [len(net_dataidx_map[r]) / total_data_points for r in party_list_this_round]
        if global_round == 0 or args.sample_num < args.n_parties:
            print(f"Dataset size weight : {fed_avg_freqs}")

        sample_sd = next(iter(nets_this_round.values())).state_dict()
        bn_stat_keys = _get_bn_stat_keys(sample_sd.keys())

        with torch.no_grad():
            if global_round >= args.pretrain_round:
                ptm_global_model = copy.deepcopy(global_w)
                n = args.sample_num

                tv_flat_checks = collect_tv_flat_checks(nets_this_round, ptm_global_model, remove_keys=bn_stat_keys) # \tau_k
                all_checks = tv_flat_checks
                _, d = all_checks.shape
                print(f"tv_flat_checks shape: {tv_flat_checks.shape}")

                all_checks_abs = clamp(torch.abs(all_checks), min_ratio=0.01, max_ratio=0.01) # |\tilde{\tau}_k|
                clamped_all_checks = torch.sign(all_checks) * all_checks_abs # \tilde{\tau}_k

                att_ratio = args.att_ratio
                all_checks_normalized = torch.sign(all_checks) * normalize(all_checks_abs, dim=1)
                intra = normalize(all_checks_abs, 1) ** 2
                intra = torch.exp(n * intra)

                inter_score = []
                for i in range(n):
                    score_i = torch.tanh(all_checks_normalized[i] * all_checks_normalized)
                    inter_i = torch.sum(score_i, dim=0)
                    inter_score.append(inter_i)
                inter = torch.vstack(inter_score)

                balancing = intra * inter
                scale = normalize(clamp(balancing, 1 - att_ratio, 0), dim=1)

                tvs = clamped_all_checks
                merged_tv = torch.sum(tvs * scale, dim=0) / torch.clamp(torch.sum(scale, dim=0), min=1e-12)

                global_vec = state_dict_to_vector(global_w, remove_keys=list(bn_stat_keys))
                merged_check = global_vec + merged_tv
                global_w = vector_to_state_dict(merged_check, global_w, remove_keys=list(bn_stat_keys))

                bn_avg = _fedavg_bn_stats(nets_this_round, fed_avg_freqs, sample_sd, bn_stat_keys)
                for k, v in bn_avg.items():
                    global_w[k] = v

            else:
                first = True
                for w_idx, net in enumerate(nets_this_round.values()):
                    net_sd = net.state_dict()
                    w = fed_avg_freqs[w_idx]
                    if first:
                        agg = {k: (v * w) for k, v in net_sd.items()}
                        first = False
                    else:
                        for k, v in net_sd.items():
                            agg[k] += v * w
                bn_avg = _fedavg_bn_stats(nets_this_round, fed_avg_freqs, agg, bn_stat_keys)
                for k, v in bn_avg.items():
                    agg[k] = v
                global_w = agg

            global_model.load_state_dict(global_w)
            global_model.cuda()

        test_acc, conf_matrix, _ = compute_accuracy(global_model, test_dl, get_confusion_matrix=True, device=device)
        record_test_acc_list.append(test_acc)

        if best_test_acc < test_acc:
            best_test_acc = test_acc
            logger.info("New Best best test acc:%f" % test_acc)
        logger.info(">> Global Model Test accuracy: %f" % test_acc)
        logger.info(">> Global Model Best accuracy: %f" % best_test_acc)
        print(">> Global Model Test accuracy: %f, Best: %f" % (test_acc, best_test_acc))

        mkdirs(args.modeldir + "developing/")
        if args.save_model:
            torch.save(
                global_model.state_dict(), args.modeldir + "developing/" + "globalmodel" + args.log_file_name + ".pth"
            )

        if args.use_wandb:
            import wandb

            wandb.log({"test_acc": test_acc, "best_test_acc": best_test_acc})

        global_model.to("cpu")

    return record_test_acc_list, best_test_acc
