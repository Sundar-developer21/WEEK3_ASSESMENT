
import pandas as pd
import torch
from torch.utils.data import Dataset


class CsvDataset(Dataset):

    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)

        self.features = torch.tensor(
            self.data.drop(columns=["target"]).values,
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            self.data["target"].values,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        return (
            self.features[index],
            self.labels[index]
        )


if __name__ == "__main__":

    print("CsvDataset class created successfully.")
