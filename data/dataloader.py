from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
import xml.etree.ElementTree as ET

ROOT_DIR=Path(__file__).resolve().parent.parent
DATASETS_DIR= ROOT_DIR / "datasets" / "VOCdevkit" / "VOC2007"

class VOCDataset(Dataset):
    def __init__(self, split):

        self.image_dir= DATASETS_DIR / "JPEGImages"
        self.annotation_dir= DATASETS_DIR / "Annotations"
        self.split_file= DATASETS_DIR / "ImageSets" / "Main" / f"{split}.txt" 

        if split not in ["train", "val", "trainval"]:
            raise ValueError("Split must be train, val, or trainval")

        if not self.split_file.exists():
            raise FileNotFoundError(f"Split file not found: {self.split_file}") 

        with open (self.split_file, "r") as f:
            self.image_ids=[line.strip() for line in f if line.strip()]

        print(f"Loaded {len(self.image_ids)} images for {split}")     

    def __len__(self):
        return len(self.image_ids)


    def __getitem__(self, index):

       image_id=self.image_ids[index]
       image_path=self.image_dir/ f"{image_id}.jpg"
 
       image=Image.open(image_path).convert("RGB")  # get the image and converted to RGB because some images can be in grayscale

       annotation_path= self.annotation_dir / f"{image_id}.xml"

       tree=ET.parse(annotation_path)  # reads the XML files
       root=tree.getroot()  # Give us access to its main element "annotation"
       
       labels=[]
       difficult=[] # Difficulty flag
       truncated=[] # Truncation flag
       boxes=[]


       for obj in root.findall("object"):
           
           labels.append(obj.find("name").text)

           difficult.append(int(obj.find("difficult").text))

           truncated.append(int(obj.find("truncated").text))

           bbox=obj.find("bndbox")

           xmin=int(bbox.find("xmin").text)
           ymin=int(bbox.find("ymin").text)
           xmax=int(bbox.find("xmax").text)
           ymax=int(bbox.find("ymax").text)

           boxes.append([xmin, ymin, xmax, ymax])

       target={
           "image_id": image_id,
           "labels": labels,
           "difficult": difficult,
           "truncated": truncated,
           "boxes":boxes
       }

       return image, target