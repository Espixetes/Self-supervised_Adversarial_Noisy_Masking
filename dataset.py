import numpy as np
from torchvision.datasets import CIFAR10
import torchvision.transforms
import noise


class NoisyCIFAR10(CIFAR10):

    def __init__(self, root, train=True, transform=None,noisy_labels_path=None, download=False):
        if not train:
            raise ValueError(
                    "NoisyCIFAR10 is intended for training data. "
                    "Use torchvision.datasets.CIFAR10 for testing."
                )
        
        if noisy_labels_path is None:
            raise ValueError(
                "noisy_labels_path must be provided"
            )
        super().__init__(root=root, train=train, transform=transform, download=download)

        self.clean_targets = np.asarray(
            self.targets, dtype=np.int64
        ).copy()
        
        self.noise_data = noise.load_noisy_labels(
            noisy_labels_path
        )

        self.is_noisy = self.noise_data["is_noisy"]



        clean_labels = self.noise_data["clean_labels"]
        noisy_labels = self.noise_data["noisy_labels"]

        if len(self.targets) != len(noisy_labels):
            raise ValueError(
                "Dataset size does not match noisy labels file"
            )

        if not np.array_equal(
            self.clean_targets, clean_labels
        ):
            raise ValueError(
                "Clean labels do not match original CIFAR-10 labels"
            )
        self.targets = noisy_labels.tolist()
        

    def __getitem__(self, index):
        image, noisy_label = super().__getitem__(index)
        clean_label = int(self.clean_targets[index])
        is_noisy = bool(self.is_noisy[index])

        return (
                image,
                noisy_label,
                index,
                clean_label,
                is_noisy
        )


    

   
def get_train_transform():
    return torchvision.transforms.Compose([
        torchvision.transforms.RandomCrop(32, padding=4),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        )
    ])

def get_test_transform():
    return torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        )
    ])