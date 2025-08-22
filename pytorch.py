import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from sentence_transformers import SentenceTransformer, util
import torch.optim  as optiom
import numpy as np
import matplotlib.pyplot as plt


# #2D Tensor
# X = np.array([x for x in range(100)])

# X = X.reshape(-1, 1)

# #1D Tensor
# y = 46+ 2 * X.flatten() 

# # plt.scatter(X, y, label='Initial Data')
# # plt.title('Pre PyTorch Data')
# # plt.xlabel('X')
# # plt.ylabel('y')
# # plt.legend()
# # plt.show()

# #create mean and std
# x_mean = np.mean(X)
# x_std = np.std(X)

# y_mean = np.mean(y)
# y_std = np.std(y)

# #normalize data
# #If std = 1, it means “on average the spread of data is ±1 around the mean,” but not that all values are restricted between mean - 1 and mean + 1.
# # if mean = 0, it means “on average the data is centered around 0,” but not that all values are between -1 and 1.
# X_normalized = (X - x_mean) / x_std
# y_normalized = (y - y_mean) / y_std


# #creates tensors
# X_tensor = torch.tensor(X_normalized, dtype=torch.float32)
# y_tensor = torch.tensor(y_normalized, dtype=torch.float32)

# # 100 row, one column. ([100,1])
# print(X_tensor.shape)
# print(y_tensor.shape)


# class LinearRegressionModel(nn.Module):
#     def __init__(self, in_features, out_features):
#         super().__init__()
#         self.linear = nn.Linear(in_features, out_features)

#     def forward(self, x):
#         return self.linear(x).squeeze()


# in_features = 1
# out_features = 1
# model = LinearRegressionModel(in_features, out_features)

# #create criterion and optimizer
# criterion = nn.MSELoss()
# optimizer = torch.optim.SGD(model.parameters(), lr=0.1)


# num_epochs =50
# for epoch in range(num_epochs):
#     # Forward pass
#     outputs = model(X_tensor)

#     #calculate loss
#     loss = criterion(outputs, y_tensor)
#     # print(f"loss: {loss:>7f}  [{epoch+1:>5d}/{num_epochs:>5d}]")

#     # Backward pass
#     optimizer.zero_grad()
#     loss.backward()
#     optimizer.step()

#     print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.30f}')


# new_x = 121
# new_x_normalized = (new_x - x_mean) / x_std
# new_x_tensor = torch.tensor(new_x_normalized, dtype=torch.float32).view(-1, 1)

# model.eval()  # Set the model to evaluation mode
# with torch.no_grad():
#     prediction_normalized = model(new_x_tensor)

# prediction_denormalized = prediction_normalized * y_std + y_mean
# print(f"Prediction for x is {new_x} is: {prediction_denormalized}")
 

#--------

# sentences = ["This is an example sentence", "Each sentence is converted"]
# target = ["This is an example sentence", "Each sentence is converted"]

# model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
# embeddings = model.encode(sentences)
# print (embeddings)


# logits = torch.tensor(embeddings)

# target_embeddings = model.encode(target)
# target_logits = torch.tensor(target_embeddings)

# cos_scores = util.cos_sim(logits, target_embeddings)[0]  # similarity with each memory

# print(cos_scores)

#---------

# Download training data from open datasets.
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor(),
)

# Download test data from open datasets.
test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor(),
)


batch_size = 64
# Create data loaders.
train_dataloader = DataLoader(training_data, batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)



# Define model
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork().to(device)
# print(model)



loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)


def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")



def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")



epochs = 30
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)
    test(test_dataloader, model, loss_fn)
print("Done!")



#----------


# from sentence_transformers import SentenceTransformer, util
# import torch

# # --- Load pretrained "brain" ---
# model = SentenceTransformer("all-MiniLM-L6-v2")

# # --- Memories ---
# memories = [
#     "I went to the park yesterday",
#     "My first day of school was exciting",
#     "I love eating pizza with friends",
#     "The trip to New York was unforgettable",
#     "I was born in Valencia, Venezuela in 1990"
# ]

# # --- Encode memories into thought vectors ---
# memory_vectors = model.encode(memories, convert_to_tensor=True)

# # --- Retrieval function ---
# def retrieve_memory(query):
#     query_vector = model.encode(query, convert_to_tensor=True)
#     cos_scores = util.cos_sim(query_vector, memory_vectors)[0]  # similarity with each memory
#     best_idx = torch.argmax(cos_scores).item()
#     return memories[best_idx], cos_scores[best_idx].item()

# # --- Example Queries ---
# query1 = "so, how was new york?"
# query2 = "Tell me about my school"
# query3 = "What do I usually eat with friends?"
# query3 = "Where was i born?"

# print("Query:", query1, "\nBest Match:", retrieve_memory(query1))
# print("Query:", query2, "\nBest Match:", retrieve_memory(query2))
# print("Query:", query3, "\nBest Match:", retrieve_memory(query3))
# print("Query:", query3, "\nBest Match:", retrieve_memory(query3))

# # adapt my code to use all-MiniLM-L6-v2 from Hugging Face