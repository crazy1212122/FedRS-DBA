import copy

import torch
import torch.nn as nn
import torch.optim as optim


def train_net(net_id, net, train_dataloader, epochs, args, logger=None):
    net.cuda()
    if logger is not None:
        logger.info("Training network %s" % str(net_id))

    if args.optimizer == "adam":
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, weight_decay=args.reg)
    elif args.optimizer == "amsgrad":
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, weight_decay=args.reg, amsgrad=True
        )
    elif args.optimizer == "sgd":
        optimizer = optim.SGD(
            filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, momentum=0.9, weight_decay=args.reg
        )

    criterion = nn.CrossEntropyLoss().cuda()

    for epoch in range(epochs):
        epoch_loss_collector = []

        for batch_idx, (x, target) in enumerate(train_dataloader):
            x, target = x.cuda(), target.cuda()
            optimizer.zero_grad()
            x.requires_grad = False
            target.requires_grad = False
            target = target.long()

            _, _, out = net(x)
            loss = criterion(out, target)

            loss.backward()
            optimizer.step()
            epoch_loss_collector.append(loss.item())
        epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
        if logger is not None:
            logger.info("Epoch: %d Loss: %f" % (epoch, epoch_loss))
    net.to("cpu")


def train_net_scaffold(net_id, net, global_model, c_local, c_global, train_dataloader, epochs, args, logger=None):
    logger.info("Training network %s" % str(net_id))

    if args.optimizer == "adam":
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, weight_decay=args.reg)
    elif args.optimizer == "amsgrad":
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, weight_decay=args.reg, amsgrad=True
        )
    elif args.optimizer == "sgd":
        optimizer = optim.SGD(
            filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, momentum=0.9, weight_decay=args.reg
        )
    criterion = nn.CrossEntropyLoss().cuda()

    cnt = 0
    c_global_para = c_global.state_dict()
    c_local_para = c_local.state_dict()

    for epoch in range(epochs):
        epoch_loss_collector = []

        for batch_idx, (x, target) in enumerate(train_dataloader):
            x, target = x.cuda(), target.cuda()
            optimizer.zero_grad()
            x.requires_grad = True
            target.requires_grad = False
            target = target.long()

            _, _, out = net(x)
            loss = criterion(out, target)

            loss.backward()
            optimizer.step()

            net_para = net.state_dict()
            for key in net_para:
                net_para[key] = net_para[key] - args.lr * (c_global_para[key] - c_local_para[key])
            net.load_state_dict(net_para)
            cnt += 1
            epoch_loss_collector.append(loss.item())

        epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
        logger.info("Epoch: %d Loss: %f" % (epoch, epoch_loss))

    c_new_para = c_local.state_dict()
    c_delta_para = copy.deepcopy(c_local.state_dict())
    global_model_para = global_model.state_dict()
    net_para = net.state_dict()
    for key in net_para:
        c_new_para[key] = (
            c_new_para[key] - c_global_para[key] + (global_model_para[key] - net_para[key]) / (cnt * args.lr)
        )
        c_delta_para[key] = c_new_para[key] - c_local_para[key]
    c_local.load_state_dict(c_new_para)

    return None, c_delta_para


def train_net_fedprox(net_id, net, global_net, train_dataloader, epochs, args, logger=None):
    logger.info("Training network %s" % str(net_id))
    net.cuda()
    if args.optimizer == "adam":
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, weight_decay=args.reg)
    elif args.optimizer == "amsgrad":
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, weight_decay=args.reg, amsgrad=True
        )
    elif args.optimizer == "sgd":
        optimizer = optim.SGD(
            filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, momentum=0.9, weight_decay=args.reg
        )

    criterion = nn.CrossEntropyLoss().cuda()

    global_weight_collector = list(global_net.cuda().parameters())

    for epoch in range(epochs):
        epoch_loss_collector = []
        for batch_idx, (x, target) in enumerate(train_dataloader):
            x, target = x.cuda(), target.cuda()

            optimizer.zero_grad()
            x.requires_grad = False
            target.requires_grad = False
            target = target.long()

            _, _, out = net(x)
            loss = criterion(out, target)

            # For fedprox
            fed_prox_reg = 0.0
            for param_index, param in enumerate(net.parameters()):
                fed_prox_reg += (args.mu / 2) * torch.norm((param - global_weight_collector[param_index])) ** 2
            loss += fed_prox_reg

            loss.backward()
            optimizer.step()

            epoch_loss_collector.append(loss.item())
        epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
        logger.info("Epoch: %d Loss: %f" % (epoch, epoch_loss))

    net.to("cpu")
    return None


def train_net_moon(net_id, net, global_net, previous_nets, train_dataloader, epochs, args, logger=None):
    logger.info("Training network %s" % str(net_id))
    net.cuda()

    if args.optimizer == "adam":
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, weight_decay=args.reg)
    elif args.optimizer == "amsgrad":
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, weight_decay=args.reg, amsgrad=True
        )
    elif args.optimizer == "sgd":
        optimizer = optim.SGD(
            filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, momentum=0.9, weight_decay=args.reg
        )

    criterion = nn.CrossEntropyLoss().cuda()

    for previous_net in previous_nets:
        previous_net.cuda()
    cos = torch.nn.CosineSimilarity(dim=-1)

    for epoch in range(epochs):
        epoch_loss_collector = []
        for batch_idx, (x, target) in enumerate(train_dataloader):
            x, target = x.cuda(), target.cuda()

            optimizer.zero_grad()
            x.requires_grad = False
            target.requires_grad = False
            target = target.long()

            _, pro1, out = net(x)
            _, pro2, _ = global_net(x)

            posi = cos(pro1, pro2)
            logits = posi.reshape(-1, 1)

            for previous_net in previous_nets:
                _, pro3, _ = previous_net(x)
                nega = cos(pro1, pro3)
                logits = torch.cat((logits, nega.reshape(-1, 1)), dim=1)

            logits /= args.temperature
            labels = torch.zeros(x.size(0)).cuda().long()

            loss2 = args.mu * criterion(logits, labels)
            loss1 = criterion(out, target)
            loss = loss1 + loss2
            loss.backward()
            optimizer.step()
            epoch_loss_collector.append(loss.item())
        epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
        logger.info("Epoch: %d Loss: %f" % (epoch, epoch_loss))
    for previous_net in previous_nets:
        previous_net.to("cpu")
    net.to("cpu")
    return None


def local_train_net(nets, args, train_dl=None, global_model=None, prev_model_pool=None, logger=None):
    acc_list = []
    if global_model:
        global_model.cuda()
    for net_id, net in nets.items():
        train_dl_local = train_dl[net_id]
        n_epoch = args.epochs
        if args.alg in ["fedavg", "fednova", "feddisco", "fedavgm", "fedavg-dp", "developing", "fedheal"]:
            train_net(net_id, net, train_dl_local, n_epoch, args, logger=logger)
        elif args.alg == "fedprox":
            train_net_fedprox(net_id, net, global_model, train_dl_local, n_epoch, args, logger=logger)
        elif args.alg == "moon":
            prev_models = []
            for i in range(len(prev_model_pool)):
                prev_models.append(prev_model_pool[i][net_id])
            train_net_moon(net_id, net, global_model, prev_models, train_dl_local, n_epoch, args, logger=logger)
    if global_model:
        global_model.to("cpu")
    return acc_list


def local_train_net_scaffold(nets, global_model, c_nets, c_global, args, train_dl=None, logger=None):
    total_delta = copy.deepcopy(global_model.state_dict())
    for key in total_delta:
        total_delta[key] = 0.0
    c_global.cuda()
    global_model.cuda()

    for idx, (net_id, net) in enumerate(nets.items()):
        train_dl_local = train_dl[net_id]
        net.cuda()
        c_nets[net_id].cuda()
        n_epoch = args.epochs

        testacc, c_delta_para = train_net_scaffold(
            net_id,
            net,
            global_model,
            c_nets[net_id],
            c_global,
            train_dl_local,
            n_epoch,
            args,
            logger=logger,
        )

        c_nets[net_id].to("cpu")
        for key in total_delta:
            total_delta[key] += c_delta_para[key] / len(c_nets)

    c_global_para = c_global.state_dict()
    for key in c_global_para:
        if c_global_para[key].type() == "torch.LongTensor":
            c_global_para[key] += total_delta[key].type(torch.LongTensor)
        elif c_global_para[key].type() == "torch.cuda.LongTensor":
            c_global_para[key] += total_delta[key].type(torch.cuda.LongTensor)
        else:
            c_global_para[key] += total_delta[key]
    c_global.load_state_dict(c_global_para)

    nets_list = list(nets.values())
    return nets_list
