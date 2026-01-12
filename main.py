import datetime
import importlib
import json
import random

import wandb
from args import get_args
from utils.utils import *

torch.set_num_threads(4)
os.environ["HTTPS_PROXY"] = "socks5h://127.0.0.1:1080"
# torch.set_num_threads(4)
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def run():
    # Configurations
    args = get_args()

    # if args.use_wandb:
    #     wandb.init()
    #     for key in dict(wandb.config):
    #         setattr(args, key, dict(wandb.config)[key])
    #     wandb.config.update(args)
    #     wandb.run.name = f"{args.alg}_{args.model}_lr{args.lr}_att{args.att_ratio}_seed{args.init_seed}_{args.partition}_local{args.epochs}_clients{args.sample_num}_lamda{args.lamda}"

    if args.dataset_form == "imagefolder":
        if args.dataset == "RS-5":
            args.datadir = "/home/swk/remote_sensing/FedRS-Bench/FedRS-5"
        elif args.dataset == "RS-15":
            args.datadir = "/home/swk/remote_sensing/fed-remote-sensing/FedRS"
    elif args.dataset_form == "parquet":
        args.datadir = "./dataset/FedRS/"
    if args.alg == "feddisco":
        args.disco = 1

    mkdirs(args.logdir)
    mkdirs(args.modeldir)
    now_time = datetime.datetime.now().strftime("%Y-%m-%d-%H%M-%S")
    print(now_time)

    dataset_logdir = str(os.path.join(args.logdir, args.dataset))
    mkdirs(dataset_logdir)
    if args.log_file_name is None:
        argument_path = f"{args.log_file_name or f'experiment_arguments-{now_time}'}.json"
    else:
        argument_path = args.log_file_name + ".json"
    with open(os.path.join(dataset_logdir, argument_path), "w") as f:
        json.dump(str(args), f)

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    log_path = f"log_{args.alg}_{args.dataset}_{args.model}_{args.partition}_val{args.val_distribution}_{now_time}.log"

    logging.basicConfig(
        filename=os.path.join(dataset_logdir, log_path),
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%m-%d %H:%M",
        level=logging.INFO,
        filemode="w",
    )
    logger = logging.getLogger()
    device = torch.device(args.device)
    seed = args.init_seed
    logger.info("#" * 100)

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    random.seed(seed)

    # Data partition of clients
    print("Training set partition")
    net_dataidx_map, traindata_cls_counts = partition_data(args)
    traindata_cls_counts = traindata_cls_counts.squeeze()

    # Choose clients per round
    n_party_per_round = args.sample_num
    party_list = [i for i in range(args.n_parties)]
    party_list_rounds = []
    if n_party_per_round != args.n_parties:
        for i in range(args.comm_round):
            party_list_rounds.append(random.sample(party_list, n_party_per_round))
    else:
        for i in range(args.comm_round):
            party_list_rounds.append(party_list)

    # Get the testing dataloader
    test_dl = get_test_dataloader(args)

    global_dist = np.ones(traindata_cls_counts.shape[1]) / traindata_cls_counts.shape[1]
    print("Length of testing set:", len(test_dl.dataset))

    # Local models initialization
    nets = init_nets(args.n_parties, args, device="cpu")
    global_models = init_nets(1, args, device="cpu")
    global_model = global_models[0]
    n_comm_rounds = args.comm_round
    if args.load_model_file:
        global_model.load_state_dict(torch.load(args.load_model_file))
        n_comm_rounds -= args.load_model_round

    # Get the training dataloaders
    train_local_dls = []
    for net_id, net in nets.items():
        train_dl_local = get_train_dataloader(args, net_id)
        train_local_dls.append(train_dl_local)

    acc_dir = os.path.join(dataset_logdir, "acc_list")
    if not os.path.exists(acc_dir):
        os.mkdir(acc_dir)
    acc_path = os.path.join(
        dataset_logdir,
        f"acc_list/{args.alg}_{args.dataset}_{args.model}_{args.partition}_val{args.val_distribution}_{now_time}.npy",
    )
    if args.server_momentum:
        moment_v = copy.deepcopy(global_model.state_dict())
        for key in moment_v:
            moment_v[key] = 0
    else:
        moment_v = None
    # Training
    print("\nTraining begins!")

    record_test_acc_list, best_test_acc = getattr(
        importlib.import_module(f"algorithms.{args.alg}"),
        f"{args.alg}_alg",
    )(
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
    )

    np.save(acc_path, np.array(record_test_acc_list))
    print(">> Global Model Best accuracy: %f" % best_test_acc)
    print(args)
    print(now_time)


if __name__ == "__main__":
    args = get_args()
    if not args.use_wandb:
        run()
    else:
        sweep_configuration = {
            "method": "grid",
            "parameters": {
                # "lr": {
                #     "values": [1e-2, 1e-1],
                # },
                "init_seed":{
                    "values": [0,1,2],
                },
            },
        }
        sweep_id = wandb.sweep(
            sweep_configuration,
            project=f"{args.dataset}",
        )
        wandb.agent(sweep_id, function=run)
