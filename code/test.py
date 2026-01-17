#!/usr/bin/python3
# -*- coding: utf-8 -*-
# @time    : 2022/10/15 14:25
# @author  : lerogo
# @file    : test.py
import argparse
import copy
import os

import nltk
import numpy as np
import yaml
from tqdm import tqdm

# from hhl_tools import get_noun_hypernyms
from hhl_tools import caseShow, get_noun_hypernyms
import json
from pathlib import Path


def get_word_freq():
    with open(file=os.path.join(os.getcwd(), "hhl_tools", "data", "word_frequency.json"), mode="r",
              encoding="utf8") as f:
        freqDict = json.load(f)
    return freqDict


if __name__ == '__main__':
    freqDict = get_word_freq()
    # print(get_noun_hypernyms("apple"))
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

    # 获得句子的上位词构建的句子
    # textData = []
    # texts = case1.test_loader.dataset.text
    # for val in tqdm(texts):
    #     valNnList = []
    #     valNnHyperList = []
    #     tmp = nltk.pos_tag(nltk.word_tokenize(val))
    #     for i in tmp:
    #         if i[1] == "NN":
    #             valNnList.append(i[0])
    #             # valNnHyperList.append(get_noun_hypernyms(i[0]))
    #             tmpValList = []
    #             for hWord in get_noun_hypernyms(i[0]):
    #                 if freqDict.get(hWord) is None or freqDict.get(hWord) < 100:
    #                     continue
    #                 tmpValList.append(hWord)
    #             valNnHyperList.append(tmpValList)
    #     hyperNN = []
    #     for i in range(len(valNnList)):
    #         tmp: str = copy.deepcopy(val)
    #         hyperNN.extend([tmp.replace(valNnList[i], j) for j in valNnHyperList[i]])
    #     textData.append({
    #         "ori": val,
    #         "hyp": hyperNN
    #     })
    # resultText = []
    # # 对文本进行检测
    # for val in tqdm(textData):
    #     text = [val.get("ori")]
    #     text.extend(val.get("hyp"))
    #     rt = case1.find_n_text_image_retrieve(text, 5)
    #     resultText.append(rt)
    # print(json.dumps(resultText, indent=4))
    # json.dump(resultText, open("./hhl-result-text-coco.json", mode="w", encoding="utf8"), indent=4)
    # exit(0)

    images = case1.test_loader.dataset.image
    imagesPath = [os.path.join(config.get("image_root"), i) for i in images]
    imageIds = [case1.test_loader.dataset.img2imgId.get(i) for i in images]
    result = {}
    for i in range(0, len(imagesPath), 10):
        ri = case1.find_n_image_text_retrieve(imagesPath[i:i + 10], n=5, imageIds=imageIds[i:i + 10])
        result.update(ri)
    print(json.dumps(result, indent=4))
    json.dump(result, open("hhl_tools/data/hhl-result-image-flickr.json", mode="w", encoding="utf8"), indent=4)
    print("\n")
