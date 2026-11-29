"""Stage the ImageNet-1K V1 weights used by the two experiments."""
import argparse
import shutil
from pathlib import Path
import torch
from torchvision import models

p=argparse.ArgumentParser()
p.add_argument("code_root",type=Path,help="directory containing roi8 and training")
a=p.parse_args()
study=a.code_root/"roi8"
folder=study/"checkpoints"
folder.mkdir(parents=True,exist_ok=True)
torch.hub.set_dir(str(study))
for name in ["AlexNet","VGG16","ResNet18","DenseNet121","MobileNet_V2","ViT_B_32","Swin_T","MaxVit_T"]:
    weights=getattr(models,name+"_Weights").IMAGENET1K_V1
    state=weights.get_state_dict(progress=True,check_hash=True)
    if name in ["AlexNet","VGG16"]:
        torch.save({k:v for k,v in state.items() if k.startswith("features.")},
                   folder/(name.lower()+"_features.pth"))
    del state
train=a.code_root/"training"/"checkpoints"
train.mkdir(exist_ok=True,parents=True)
shutil.copyfile(folder/"resnet18-f37072fd.pth",train/"resnet18-f37072fd.pth")
