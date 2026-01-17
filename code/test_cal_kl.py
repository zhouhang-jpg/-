#!/usr/bin/python3
# -*- coding: utf-8 -*-
# @time    : 2022/10/25 15:41
# @author  : lerogo
# @file    : test_cal_kl.py

import argparse
import copy
import os
import random
import time

import nltk
import numpy as np
import scipy
import yaml
from tqdm import tqdm

# from hhl_tools import get_noun_hypernyms
from hhl_tools import caseShow, get_noun_hypernyms
import json
from pathlib import Path

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/Retrieval_flickr.yaml')
    parser.add_argument('--output_dir', default='output/Retrieval_flickr')
    parser.add_argument('--checkpoint', default='')
    parser.add_argument('--text_encoder', default='bert-base-uncased')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--distributed', default=True, type=bool)
    args = parser.parse_args()

    config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # yaml.dump(config, open(os.path.join(args.output_dir, 'config.yaml'), 'w'))
    # 图片地址
    dataSetrootPath = config.get("image_root")

    print("----------加载模型")
    case1 = caseShow(args, config)

    random.seed(int(time.time()))
    # 取任意n张图片
    nImgs = 10
    imgInds = random.sample(range(0, len(case1.test_loader.dataset.image)), nImgs)
    print("imgInds: ", imgInds)
    # 计算选取出来的n张图片的KL散度
    result, textInds = case1.cal_kl_by_n_imgs(imgInds)

    # 给result中的每个值+1e-9
    for i1, val in enumerate(result):
        for i2, i in enumerate(val):
            result[i1][i2] = np.add(i, 1e-9)

    print(result[0][0].shape, result[0][1].shape, result[0][2].shape, result[0][3].shape)

    with open(os.path.join(os.getcwd(), "hhl_tools", "data", "kl_sim.csv"), mode="w", encoding="utf8") as f:
        f.write("sim,type\n")
        for ind, val in enumerate(result[0]):
            for i in val[0]:
                f.write("{},{}\n".format(float(i), ["i-all img", "i-all text", "t-all img", "t-all text"][ind]))
        f.flush()


    # def kl_fun(p, q):
    #     p = np.array(p)
    #     q = np.array(q)
    #     # 对pq归一化
    #     p = np.divide(p, sum(p))
    #     q = np.divide(q, sum(q))
    #     p = list(p)
    #     q = list(q)
    #     import math
    #     # 计算kl散度
    #     return sum(_p * (math.log(_p) - math.log(_q)) for (_p, _q) in zip(p, q) if _p != 0 and _q != 0)


    # 计算KL散度
    klResult = []
    # for val in result:
    #     klResult.append([
    #         float(kl_fun(val[0][0], val[1][0])),
    #         float(kl_fun(val[0][0], val[2][0])),
    #         float(kl_fun(val[0][0], val[3][0])),
    #         float(kl_fun(val[1][0], val[2][0])),
    #         float(kl_fun(val[1][0], val[3][0])),
    #         float(kl_fun(val[2][0], val[3][0]))
    #     ])
    for val in result:
        klResult.append([
            float(scipy.stats.entropy(val[0][0], val[1][0]) + 1e-7),
            float(scipy.stats.entropy(val[0][0], val[2][0]) + 1e-7),
            float(scipy.stats.entropy(val[0][0], val[3][0]) + 1e-7),
            float(scipy.stats.entropy(val[1][0], val[2][0]) + 1e-7),
            float(scipy.stats.entropy(val[1][0], val[3][0]) + 1e-7),
            float(scipy.stats.entropy(val[2][0], val[3][0]) + 1e-7)
        ])
    writeResult = []
    for i in range(len(imgInds)):
        writeResult.append({
            "img": case1.test_loader.dataset.image[imgInds[i]],
            "text": case1.test_loader.dataset.text[textInds[imgInds[i]]],
            "kl": klResult[i]
        })
    print(json.dumps(writeResult, indent=4))
    with open(os.path.join(os.getcwd(), "hhl_tools", "data", "kl_result.json"), mode="w", encoding="utf8") as f:
        json.dump(writeResult, f, indent=4)
    # 对所有图片任取一个句子
    # print(case1.cal_kl_by_n_imgs(imgInds))

    # print(case1.test_text_embeds.shape, "  ", case1.test_text_feats.shape, "  ", case1.test_text_atts.shape, "  ",
    #       case1.test_image_feats.shape, "  ", case1.test_image_embeds.shape)
