import torch
import pickle
from models import MLPPolicy
from torch.utils.data import Dataset, DataLoader


class MyData(Dataset):

    def __init__(self, loadname):
        self.data = pickle.load(open(loadname, "rb"))
        self.data = torch.FloatTensor(self.data)
        print("imported dataset of length:", len(self.data))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def train_model(loadname):

    print("[-] training bc")
    EPOCH = 1000
    LR    = 0.001

    model     = MLPPolicy(state_dim=10, hidden_dim=128, action_dim=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print("[-] loading data: " + loadname)
    train_data = MyData(loadname)
    BATCH_SIZE = int(len(train_data) / 10.)
    print("my batch size is:", BATCH_SIZE)
    train_set  = DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(EPOCH + 1):
        for batch, x in enumerate(train_set):

            # first 10 columns = state, next 4 = expert action
            states      = x[:, 0:10]
            actions     = x[:, 10:14]
            actions_hat = model(states)

            loss = model.mse_loss(actions, actions_hat)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % 500 == 0:
            print(epoch, loss.item())
            torch.save(model.state_dict(), "model_weights")

    return model


if __name__ == "__main__":
    train_model("dataset.pkl")
