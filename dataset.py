from datasets import load_dataset
from torch.utils.data import Dataset
import torchvision.transforms as T
import torch
from PIL import Image


class HFDataset(Dataset):
    """
    Generic HuggingFace dataset wrapper.

    Supports:
    - image classification
    - integer or string labels
    - custom image/label extractors
    - map-style datasets
    - optional label encoding
    """

    def __init__(
        self,
        dataset_name,
        split="train",
        image_column="image",
        label_column="label",
        transform=None,
        target_transform=None,
        encode_labels=True,
        dataset_kwargs=None,
    ):
        dataset_kwargs = dataset_kwargs or {}

        self.dataset = load_dataset(
            dataset_name,
            split=split,
            **dataset_kwargs
        )

        self.image_column = image_column
        self.label_column = label_column

        self.transform = transform or T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2, 0.1),
            T.ToTensor(),
        ])

        self.target_transform = target_transform

        self.label2id = None
        self.id2label = None

        if encode_labels:
            self._build_label_mapping()

    def _build_label_mapping(self):
        """
        Build string->int mapping.

        Skips if labels are already numeric.
        """
        first_label = self.dataset[0][self.label_column]

        if isinstance(first_label, str):
            labels = self.dataset.unique(self.label_column)

            self.label2id = {
                label: idx
                for idx, label in enumerate(sorted(labels))
            }

            self.id2label = {
                idx: label
                for label, idx in self.label2id.items()
            }

    def _process_image(self, image):
        if not isinstance(image, Image.Image):
            return image

#        image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image

    def _process_label(self, label):
        if self.label2id is not None:
            label = self.label2id[label]

        if self.target_transform:
            label = self.target_transform(label)

        return torch.as_tensor(label)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]

        image = self._process_image(
            sample[self.image_column]
        )

        label = self._process_label(
            sample[self.label_column]
        )

        return image, label
