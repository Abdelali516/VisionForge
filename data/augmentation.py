import random
from PIL import Image, ImageEnhance
import torch

class VOCAugmentation:
    def __init__(self, horizontal_flip_prob=0.5, 
                vertical_flip_prob=0.0, 
                color_jitter_prob=0.5, 
                brightness=0.2, 
                contrast=0.2, 
                saturation=0.2,
                scale_range=(0.8, 1.2),
                translation_prob=0.5,
                translation_range=0.1,
                crop_prob=0.5,
                crop_scale_range=(0.8, 1.0),
                min_crop_visibility=0.25
            ):

        self.horizontal_flip_prob=horizontal_flip_prob
        self.vertical_flip_prob=vertical_flip_prob
        self.color_jitter_prob=color_jitter_prob
        self.brightness=brightness
        self.contrast=contrast
        self.saturation=saturation
        self.scale_range=scale_range
        self.translation_prob=translation_prob
        self.translation_range=translation_range
        self.crop_prob=crop_prob
        self.crop_scale_range=crop_scale_range
        self.min_crop_visibility=min_crop_visibility

    def __call__(self, image, target):

        width, height = image.size
        target=target.copy()
        boxes=target["boxes"].tolist() # convert tensor into a regular list
        kept_indices = list(range(len(boxes))) # list our objects

        # Horizontal Flip
        if random.random() < self.horizontal_flip_prob:

            image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            flipped_boxes=[]

            for box in boxes:
                xmin, ymin, xmax, ymax = box

                flipped_boxes.append([
                    width - xmax, 
                    ymin, 
                    width - xmin, 
                    ymax
                ])

            boxes=flipped_boxes

        # Vertical Flip
        if random.random() < self.vertical_flip_prob:

            image=image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

            flipped_boxes=[]

            for box in boxes:
                xmin, ymin, xmax, ymax = box

                flipped_boxes.append([
                    xmin, 
                    height - ymax, 
                    xmax, 
                    height - ymin
                ])

            boxes=flipped_boxes

        # Random Cropping
        if random.random() < self.crop_prob:

            crop_scale = random.uniform(
                *self.crop_scale_range
            )

            crop_width = max(1, int(width * crop_scale))
            crop_height = max(1, int(height * crop_scale))

            left = random.randint(0, width - crop_width)
            top = random.randint(0, height - crop_height)

            right = left + crop_width
            bottom = top + crop_height

            image = image.crop(
                (left, top, right, bottom)
            )

            # Resize cropped image back to original dimensions.
            image = image.resize(
                (width, height),
                Image.Resampling.BILINEAR
            )

            scale_x = width / crop_width
            scale_y = height / crop_height

            cropped_boxes = []
            cropped_indices = []

            for i, box in enumerate(boxes):

                xmin, ymin, xmax, ymax = box

                original_area = (
                    (xmax - xmin) * (ymax - ymin)
                )

                # Move box coordinates relative to crop.
                xmin -= left
                xmax -= left
                ymin -= top
                ymax -= top

                # Clip box to crop boundaries.
                xmin = max(0, min(xmin, crop_width))
                xmax = max(0, min(xmax, crop_width))
                ymin = max(0, min(ymin, crop_height))
                ymax = max(0, min(ymax, crop_height))

                visible_area = (
                    (xmax - xmin) * (ymax - ymin)
                )

                if original_area <= 0:
                    continue

                visibility = visible_area / original_area

                # Ignore objects mostly removed by cropping.
                if visibility < self.min_crop_visibility:
                    continue

                # Resize box coordinates with the cropped image.
                cropped_boxes.append([
                    xmin * scale_x,
                    ymin * scale_y,
                    xmax * scale_x,
                    ymax * scale_y
                ])

                cropped_indices.append(kept_indices[i])

            boxes = cropped_boxes
            kept_indices = cropped_indices

        # Random Scaling
        scale=random.uniform(*self.scale_range)
        if scale != 1:

            new_width = max( 1, int(width * scale))
            new_height = max( 1, int(height * scale))

            image=image.resize(
                (new_width, new_height),
                Image.Resampling.BILINEAR
            )

            pad_x= (width - new_width) // 2
            pad_y = (height - new_height) // 2

            canvas=Image.new(
                "RGB",
                (width, height),
                (114, 114, 114)
            )

            canvas.paste(image,(pad_x, pad_y))
            image=canvas

            scale_x = new_width / width
            scale_y = new_height / height

            adjusted_boxes=[]
            adjusted_indices=[]

            for i, box in enumerate(boxes):
                xmin, ymin, xmax, ymax = box

                xmin=max(0, min(xmin * scale_x + pad_x, width))
                ymin=max(0, min(ymin * scale_y + pad_y, height))
                xmax=max(0, min(xmax * scale_x + pad_x, width))
                ymax=max(0, min(ymax * scale_y + pad_y, height))

                if xmax > xmin and ymax > ymin:
                    adjusted_boxes.append([
                        xmin, ymin, xmax, ymax
                    ])

                    adjusted_indices.append(kept_indices[i])

            boxes=adjusted_boxes
            kept_indices=adjusted_indices

        # Random Translation
        if random.random() < self.translation_prob:

            max_dx=int(width * self.translation_range)
            max_dy=int(height * self.translation_range)

            dx=random.randint(-max_dx, max_dx)
            dy=random.randint(-max_dy, max_dy)

            canvas=Image.new(
                "RGB",
                (width, height),
                (114, 114, 114)
            )

            canvas.paste(
                image,
                (dx, dy)
            )
            image=canvas

            translated_box=[]
            translated_indices=[]

            for i, box in enumerate(boxes):
                xmin, ymin, xmax, ymax = box

                xmin=max(0, min(xmin + dx , width))
                ymin=max(0, min(ymin + dy, height))
                xmax=max(0, min(xmax + dx, width))
                ymax=max(0, min(ymax + dy, height))

                if xmax > xmin and ymax > ymin:
                    translated_box.append([
                        xmin, ymin, xmax, ymax
                    ])

                    translated_indices.append(kept_indices[i])

            boxes=translated_box
            kept_indices=translated_indices

        # Color Jitter
        if random.random() < self.color_jitter_prob:
            if self.brightness > 0:
                factor=random.uniform(
                    max(0, 1 - self.brightness),
                    1+self.brightness
                )

                image=ImageEnhance.Brightness(image).enhance(factor)

            if self.contrast > 0:
                factor=random.uniform(
                    max(0, 1 - self.contrast),
                    1+self.contrast
                )

                image=ImageEnhance.Contrast(image).enhance(factor)

            if self.saturation > 0:
                factor=random.uniform(
                    max(0, 1 - self.saturation),
                    1+self.saturation
                )

                image=ImageEnhance.Color(image).enhance(factor)

        for key in ("labels", "difficult", "truncated"):

            if key in target:
                assert len(target[key]) == len(target["boxes"])

                if torch.is_tensor(target[key]):

                    indices=torch.tensor(
                        kept_indices,
                        dtype=torch.long,
                        device=target[key].device
                    )

                    target[key]=target[key][indices]

                else:

                    target[key]=[target[key][i] for i in kept_indices]

        target["boxes"]=torch.tensor(
            boxes,
            dtype=torch.float32
        ).reshape(-1, 4)

        return image, target

            