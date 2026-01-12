"""
PCB (Parameter-wise Component Balancing) 模型合并算法实现
该脚本实现了基于参数级组件平衡的模型合并方法，用于将多个预训练模型合并为一个更优的模型
"""

import os
import torch
import logging
import numpy as np
import copy
import torch.nn.functional as F
from collections import OrderedDict

# from utils.eval import eval_single_dataset
# from utils.tpa_utils import loadCheckpoint_intoModel, vector_to_state_dict # !!!!
from args import get_args

# logger = logging.getLogger("root")

# ==================== 配置和初始化 ====================

args = get_args()  # 解析命令行参数


def model_merge(reference_state_dict, merged_tv, flat_ptm, model, args):
    # 合并预训练模型参数和任务特定参数
    merged_check = flat_ptm + merged_tv
    # 将扁平化参数转换回状态字典格式
    merged_checkpoint = vector_to_state_dict(merged_check, reference_state_dict, remove_keys=[])
    # 将合并后的检查点加载到模型中
    model = loadCheckpoint_intoModel(merged_checkpoint, model)
    # acc_lst = []
    # # 在多个数据集上评估模型性能
    # for dataset in datasets:
    #     top1 = eval_single_dataset(model, dataset, args)
    #     acc_lst.append(top1)
    # # 计算平均准确率
    # avg_acc = sum(acc_lst)/len(acc_lst)
    return model


def piecewise_function(x, ratios=[0.039], scores=[1, 0]):
    """
    分段函数，根据输入值的排序位置分配不同的分数

    Args:
        x: 输入张量
        ratios: 分段比例列表，定义每个分段的边界
        scores: 每个分段对应的分数

    Returns:
        分段函数的结果张量
    """
    assert len(ratios) + 1 == len(scores)  # 确保比例和分数数量匹配
    # 按降序排列输入值
    sorted_x, _ = torch.sort(x, descending=True)
    # 计算每个分段的索引位置
    ratio_idx = [int(len(x) * ratio) for ratio in ratios]
    # 获取分段边界值
    values = [sorted_x[idx] for idx in ratio_idx]
    values.insert(0, sorted_x[0])  # 添加最大值
    values.append(sorted_x[-1])  # 添加最小值
    # 初始化输出张量
    y = torch.zeros_like(x)
    # 为每个分段分配对应的分数
    for i in range(len(scores)):
        y += ((x <= values[i]) & (x > values[i + 1])).float() * scores[i]
    return y


def normalize(x, dim=0):
    """
    对张量进行最小-最大归一化

    Args:
        x: 输入张量
        dim: 归一化的维度

    Returns:
        归一化后的张量，值域为[0, 1]
    """
    # 计算指定维度的最小值和最大值
    min_values, _ = torch.min(x, dim=dim, keepdim=True)
    max_values, _ = torch.max(x, dim=dim, keepdim=True)
    # 执行最小-最大归一化
    y = (x - min_values) / (max_values - min_values)
    return y


def clamp(x, min_ratio=0, max_ratio=0):
    """
    根据比例对张量进行裁剪，移除极值
oi
    Args:
        x: 输入张量
        min_ratio: 最小比例，用于确定下界
        max_ratio: 最大比例，用于确定上界

    Returns:
        裁剪后的张量
    """
    if len(x.size()) == 1:  # 一维张量
        d = x.size(0)
        sorted_x, _ = torch.sort(x)
        # 根据比例计算裁剪边界
        min = sorted_x[int(d * min_ratio)]
        max = sorted_x[int(d * (1 - max_ratio) - 1)]
    else:  # 多维张量
        d = x.size(1)
        sorted_x, _ = torch.sort(x, dim=1)
        # 在指定维度上根据比例计算裁剪边界
        min = sorted_x[:, int(d * min_ratio)].unsqueeze(1)
        max = sorted_x[:, int(d * (1 - max_ratio) - 1)].unsqueeze(1)
    # 执行裁剪操作
    clamped_x = torch.clamp(x, min, max)
    return clamped_x


def act(x):
    y = torch.tanh(x)  # 使用tanh激活函数，其他可选: x**7; torch.relu(x)
    return y


def check_state_dicts_equal(state_dict1, state_dict2):
    if set(state_dict1.keys()) != set(state_dict2.keys()):
        return False

    for key in state_dict1.keys():
        if not torch.equal(state_dict1[key], state_dict2[key]):
            return False

    return True


def check_parameterNamesMatch(checkpoints):
    parameter_names = set(checkpoints[0].keys())

    if len(checkpoints) >= 2:
        # raise ValueError("Number of models is less than 2.")
        for checkpoint in checkpoints[1:]:
            current_parameterNames = set(checkpoint.keys())
            if current_parameterNames != parameter_names:
                raise ValueError(
                    "Differing parameter names in models. "
                    f"The different parameters are {parameter_names.symmetric_difference(current_parameterNames)}"
                )


def state_dict_to_vector(state_dict, remove_keys=[]):
    shared_state_dict = copy.deepcopy(state_dict)
    for key in remove_keys:
        if key in shared_state_dict:
            del shared_state_dict[key]
    sorted_shared_state_dict = OrderedDict(sorted(shared_state_dict.items()))
    return torch.nn.utils.parameters_to_vector([value.reshape(-1) for key, value in sorted_shared_state_dict.items()])


def load_vit(merging_tasks, load_dir):

    # dump_dir = BASIC_INFORMATION[model_key]["dump_dir"]
    # base_model = BASIC_INFORMATION[model_key]["base_model"]
    # load_dir = BASIC_INFORMATION[model_key]["load_dir"]

    # load the finetune and pretrained checkpoints
    filepaths = [os.path.join(load_dir, task, "finetuned.pt") for task in merging_tasks]
    ft_checks = [torch.load(fp).state_dict() for fp in filepaths]
    ptm_check = torch.load(os.path.join(load_dir, "zeroshot.pt")).state_dict()
    # ptm_check = torch.load(os.path.join(load_dir, "ties_merged.pt")).state_dict()

    # check if all checkpoints have the same paramters.
    check_parameterNamesMatch(ft_checks + [ptm_check])

    remove_keys = []
    reshape_keys = []
    for key in remove_keys + reshape_keys:
        ptm_check[key] = ptm_check[key][: len(ft_checks[0][key]), :]

    flat_ft = torch.vstack([state_dict_to_vector(check, remove_keys) for check in ft_checks])
    flat_ptm = state_dict_to_vector(ptm_check, remove_keys)
    tv_flat_checks = flat_ft - flat_ptm

    # check if the vectorized state dicts can be converted back to the original state dicts.
    assert check_state_dicts_equal(vector_to_state_dict(flat_ptm, ft_checks[0], remove_keys), ptm_check)
    assert check_state_dicts_equal(vector_to_state_dict(flat_ptm, ptm_check, remove_keys), ptm_check)
    assert all(
        [
            check_state_dicts_equal(vector_to_state_dict(flat_ft[i], ptm_check, remove_keys), ft_checks[i])
            for i in range(len(ft_checks))
        ]
    )

    # logger.info(
    #     f"Pretrained Model: {base_model}\tMean:{flat_ptm.mean():.6f}\tSTD: {flat_ptm.std():.6f}"
    # )
    # logger.info(
    #     f"Pretrained Model:  Mean:{flat_ptm.mean():.6f}\tSTD: {flat_ptm.std():.6f}"
    # )
    # logger.info(f"Merging tasks: {merging_tasks}")
    # logger.info(
    #     f"Finetune checkpoint \tMean:{flat_ft.mean(dim=1)}\tSTD: {flat_ft.std(dim=1)}"
    # )
    # logger.info(
    #     f"Task Vector Finetune checkpoint\tMean:{tv_flat_checks.mean(dim=1)}\tSTD: {tv_flat_checks.std(dim=1)}"
    # )

    return tv_flat_checks, flat_ptm, flat_ft, ft_checks, ptm_check, remove_keys


def loadCheckpoint_intoModel(checkpoint, model):
    """_summary_

    Args:
        checkpoint (_type_): _description_
        model (_type_): _description_

    Returns:
        _type_: _description_
    """
    modelParameters_names = set(checkpoint.keys())
    modelStateDict_keys = set(model.state_dict().keys())

    assert modelParameters_names.issubset(modelStateDict_keys)
    # The encoder and decoder embedding tokens are always tied to the shared weight and so should never be a paremeter
    # assert set(
    #     [
    #         "transformer.decoder.embed_tokens.weight",
    #         "transformer.encoder.embed_tokens.weight",
    #     ]
    # ).issubset(modelStateDict_keys.difference(modelParameters_names))

    # Must tie the encoder and decoder embeddings to the shared weight if the shared weight is a parameter.
    if "transformer.shared.weight" in checkpoint:
        checkpoint["transformer.decoder.embed_tokens.weight"] = checkpoint["transformer.shared.weight"]
        checkpoint["transformer.encoder.embed_tokens.weight"] = checkpoint["transformer.shared.weight"]

    update_stats = model.load_state_dict(checkpoint, strict=False)
    # logger.info(f"Missing keys: {update_stats.missing_keys}")
    # logger.info(f"Unexpected keys: {update_stats.unexpected_keys}")

    if "transformer.shared.weight" in checkpoint:
        del checkpoint["transformer.decoder.embed_tokens.weight"]
        del checkpoint["transformer.encoder.embed_tokens.weight"]

    return model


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
