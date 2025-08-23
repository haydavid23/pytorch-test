import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from sentence_transformers import SentenceTransformer, util
import torch.optim  as optiom
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import pandas as pd
import re


#test1

schema={
    "Projects": {
      "desc": "Projects",
      "columns": {
        "Id": "primary key - project identifier",
        "cbat_Id": "CBAT system identifier",
        "Name": "project name/title",
        "fiscalYearId": "fiscal year for the project",
        "IsActive": "soft delete flag"
      }
    },
    "ProposedBudget": {
      "desc": "Proposed budgets",
      "columns": {
        "Id": "primary key",
        "revenueScheduleExpenditureId": "foreign key to revenue schedule expenditure",
        "fiscalYearId": "fiscal year for the budget",
        "proposedAmount": "base proposed budget amount",
        "CalculatedFormulaValue": "result of formula calculation",
        "LastCalculationDate": "timestamp of last calculation",
        "IsCalculationStale": "flag indicating if calculation needs refresh",
        "IsManual": "flag to override formula with manual amount",
        "IsActive": "soft delete flag"
      }
    },
    "RevenueScheduleExpenditure": {
      "desc": "Revenue schedule expenditures",
      "columns": {
        "Id": "primary key",
        "ProjectAccountActivitiesId": "foreign key to project account activities",
        "ProjectsId": "project identifier",
        "ProjectAccountsId": "project account identifier",
        "ProgramsId": "program identifier",
        "AdoptedAmount": "adopted budget amount",
        "ForecastAmount": "forecasted amount",
        "PriorActuals": "prior year actual amounts",
        "fiscalYearId": "fiscal year",
        "CalculatedFormulaValue": "formula calculation result",
        "IsManual": "manual override flag",
        "IsCalculationStale": "calculation staleness flag",
        "LastCalculationDate": "last calculation timestamp",
        "ExternalFunding": "external funding indicator",
        "IsActive": "soft delete flag"
      }
    }
  }


model = SentenceTransformer("all-MiniLM-L6-v2")


table_texts, table_keys = [], []
col_texts, col_keys = [], []

for t, meta in schema.items():
    table_texts.append(f"{t}: {meta['desc']}")
    table_keys.append(t)
    for c, cdesc in meta["columns"].items():
        col_texts.append(f"{t}.{c}: {cdesc}")
        col_keys.append((t, c))

table_embs = model.encode(table_texts, normalize_embeddings=True)
col_embs   = model.encode(col_texts, normalize_embeddings=True)


def top_k(sim_matrix, keys, k=5):
    idx = np.argsort(-sim_matrix)[:k]
    return [(keys[i], float(sim_matrix[i])) for i in idx]

def interpret(query):
    q_emb = model.encode([query], normalize_embeddings=True)[0]
    table_sims = table_embs @ q_emb
    col_sims   = col_embs @ q_emb

    top_tables = top_k(table_sims, table_keys, k=3)
    top_cols   = top_k(col_sims,   col_keys,  k=6)

    # crude filter extraction (improve as needed)
    year = None
    m = re.search(r"\b(20\d{2})\b", query)    # e.g., 2024
    if m: year = int(m.group(1))

    # terms in quotes as exact-match filters
    quoted = re.findall(r"'([^']+)'|\"([^\"]+)\"", query)
    phrases = [q1 or q2 for q1, q2 in quoted]

    return top_tables, top_cols, {"year": year, "phrases": phrases}




def classify_intent(query):
    q = query.lower()
    if any(w in q for w in ["insert ", "add ", "create "]): return "INSERT"
    if any(w in q for w in ["update ", "set "]):            return "UPDATE"
    if any(w in q for w in ["delete ", "remove "]):         return "DELETE"
    return "SELECT"



joins = {
    # prspb -> prs
    ("ProjectRevenueScheduleProposedBudget", "ProjectRevenueSchedule"):
        "JOIN ProjectRevenueSchedule ON ProjectRevenueSchedule.Id = ProjectRevenueScheduleProposedBudget.ProjectsRevenueScheduleId",

    # prs -> p
    ("ProjectRevenueSchedule", "Projects"):
        "JOIN Projects ON Projects.Id = ProjectRevenueSchedule.ProjectId",

    # prs -> fy
    ("ProjectRevenueSchedule", "FiscalYear"):
        "JOIN FiscalYear ON FiscalYear.Id = ProjectRevenueSchedule.FiscalYearId",

    # reverse directions so we can start at Projects or FiscalYear too
    ("Projects", "ProjectRevenueSchedule"):
        "JOIN ProjectRevenueSchedule ON ProjectRevenueSchedule.ProjectId = Projects.Id",

    ("FiscalYear", "ProjectRevenueSchedule"):
        "JOIN ProjectRevenueSchedule ON ProjectRevenueSchedule.FiscalYearId = FiscalYear.Id",

    # prs -> prspb (forward)
    ("ProjectRevenueSchedule", "ProjectRevenueScheduleProposedBudget"):
        "JOIN ProjectRevenueScheduleProposedBudget ON ProjectRevenueScheduleProposedBudget.ProjectsRevenueScheduleId = ProjectRevenueSchedule.Id",
}

def build_select(query):
    intent = classify_intent(query)
    if intent != "SELECT":
        return {"error": f"Only SELECT supported in this demo (got {intent})."}

    top_tables, top_cols, filters = interpret(query)

    # Heuristic: pick the most relevant fact table if present
    fact = None
# After you compute: top_tables = top_k(table_sims, table_keys, k=3)
    if not top_tables:
        return {"error": "No tables matched the query."}
    
    #fact is the first table in the top_tables list(with highest similarity)
    fact = top_tables[0][0]

    # alias fact
    alias = "f"
    from_clause = f"{fact} {alias}"

    # add recommended joins based on cookbook
    join_clauses = []

    # try to connect common neighbors
    def try_join(a, b, a_alias, b_alias):
        k = (a, b)
        if k in joins:
            join_clauses.append(joins[k].replace(a, a_alias).replace(b, b_alias))

    if fact == "ProjectRevenueScheduleProposedBudget":
        # prspb -> prs -> projects/fy
        from_clause = "ProjectRevenueScheduleProposedBudget prspb"
        try_join("ProjectRevenueScheduleProposedBudget","ProjectRevenueSchedule","prspb","prs")
        try_join("ProjectRevenueSchedule","Projects","prs","p")
        try_join("ProjectRevenueSchedule","FiscalYear","prs","fy")

    elif fact == "Projects":
        from_clause = "Projects p"
    # p -> prs -> fy ; optionally prs -> prspb
        try_join("Projects", "ProjectRevenueSchedule", "p", "prs")
        try_join("ProjectRevenueSchedule", "FiscalYear", "prs", "fy")
    # include budgets only if you need them
        try_join("ProjectRevenueSchedule", "ProjectRevenueScheduleProposedBudget", "prs", "prspb")

    # pick select columns: prefer measures + group-by hints
    select_cols = ["p.Name AS ProjectName"] if "p" in " ".join(join_clauses) else []
    if fact == "ProjectRevenueScheduleProposedBudget":
        select_cols.append("fy.Year AS FiscalYear")
        select_cols.append("SUM(prspb.ProposedAmount) AS TotalProposed")

    group_cols = []
    if "fy.Year AS FiscalYear" in select_cols: group_cols.append("fy.Year")
    if "p.Name AS ProjectName" in select_cols: group_cols.append("p.Name")

    # filters
    where = []
    params = {}

    if filters["year"] is not None:
        where.append("fy.Year = :year")
        params["year"] = filters["year"]

    # quoted phrases -> try to match project name if joined
    for i,ph in enumerate(filters["phrases"]):
        if "p.Name AS ProjectName" in select_cols:
            where.append(f"p.Name ILIKE :ph{i}")
            params[f"ph{i}"] = f"%{ph}%"

    sql = "SELECT " + (", ".join(select_cols) if select_cols else "*") + \
          "\nFROM " + from_clause + \
          ("\n" + "\n".join(join_clauses) if join_clauses else "") + \
          ("\nWHERE " + " AND ".join(where) if where else "") + \
          ("\nGROUP BY " + ", ".join(group_cols) if group_cols else "")

    return {"sql": sql, "params": params, "debug": {
        "top_tables": top_tables, "top_columns": top_cols
    }}



query = "select * from projects"
result = build_select(query)

print("Generated SQL:")
print(result["sql"])
print("Parameters:", result["params"])
#----------

# #activation functions

# #definition
# #activation functions = apply a non-linear transformation to the input data, allowing the model to learn complex patterns.

# logits = torch.tensor([[2.5, 0.4, 1.1],[0.1, 2.2, 0.6],[0.3, 0.3, 3.0]])
# softmax = torch.softmax(logits, dim=1)

# #softmax function converts logits to probabilities
# #softmax takes logits and normalizes them into a probability distribution
# #logits = raw model outputs, can be any real number. raw scores from the output layer of a neural network linear transformation

# #activation functions are used to introduce non-linearity into the model, allowing it to learn complex relationships in the data.
# # Yes — activation functions wrap and reshape the space so that each subsequent linear transformation can carve out more complex boundaries. 
# # Without activations, all your layers collapse into one linear transformation (just one straight line/plane).

# class SimpleNN(nn.Module):
#     def __init__(self, input_size, hidden_size, output_size):
#         super(SimpleNN, self).__init__()
#         self.layer1 = nn.Linear(input_size, hidden_size)
#         self.LeakyReLU = nn.LeakyReLU(negative_slope=0.01)
#         self.layer2 = nn.Linear(hidden_size, output_size)

#     def forward(self, x):
#         x=self.layer1(x)
#         x = self.LeakyReLU(x)
#         x = self.layer2(x)
#         return x
    



# input_size = 10
# hidden_size = 20
# output_size = 1
# model = SimpleNN(input_size, hidden_size, output_size)

# input_data = torch.randn(5, input_size)  # Batch of 5 samples
# output_data = model(input_data)

# print(input_data)
# print(output_data)

#--------------

#Multi Classification model
# iris = load_iris()
# X = iris.data
# y= iris.target


# iris_df = pd.DataFrame({
#    'X1':X[:,0],
#    'X2':X[:,0],
#    'X3':X[:,0],
#    'X4':X[:,0],
#    'Y':y
# })
# # print (iris_df)


# X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)


# scaler = StandardScaler()
# X_train = scaler.fit_transform(X_train)
# X_test = scaler.transform(X_test)


# device = "cuda" if torch.cuda.is_available() else "cpu"


# X_train_tensor = torch.tensor(X_train,dtype=torch.float).to(device)
# y_train_tensor = torch.tensor(y_train,dtype=torch.int64).to(device)
# X_test_tensor = torch.tensor(X_test,dtype=torch.float).to(device)
# y_test_tensor = torch.tensor(y_test,dtype=torch.int64).to(device)




# class SimpleClassifier(nn.Module):
#    def __init__(self, in_features, out_features):
#        super().__init__()
#        self.layer_1 = nn.Linear(in_features,120)
#        self.layer_2 = nn.Linear(120,10)
#        self.layer_3 = nn.Linear(10, out_features)


#    def forward(self, x):
#        x = self.layer_3(self.layer_2(self.layer_1(x)))
#        return x


# in_feature = X_train.shape[1]
# num_classes = len(set(y))


# model = SimpleClassifier(in_feature, num_classes).to(device)


# criterion = nn.CrossEntropyLoss()
# optimizer = optiom.SGD(model.parameters(), lr=0.01)


# num_epochs = 1000


# for epoch in range(num_epochs):
#    model.train()


#    #forward pass
#    outputs= model(X_train_tensor)
#    loss = criterion(outputs, y_train_tensor)


#    #accrucy score
#    _, predicted_labels = torch.max(outputs,1)
#    correct_prediction = (predicted_labels == y_train_tensor).sum().item()


#    total_sample = len(y_train_tensor)
#    acc = correct_prediction / total_sample


#    optimizer.zero_grad()
#    loss.backward()
#    optimizer.step()


#    if(epoch + 1) % 10 == 0:
#        print(f'epoch[{epoch +1}/{num_epochs}], loss:{loss.item():.4f}, acc:{acc}')




# #evaluation mode
# model.eval()
# with torch.inference_mode():
#    outputs = model(X_test_tensor)
#    _, predicted = torch.max(outputs,1)


#    acc = accuracy_score(y_test, predicted.tolist())


#    predicted_tensor = predicted.clone().detach()
#    loss = criterion(outputs, predicted_tensor)


#    print(f'loss:{loss.item():.4f}, acc:{acc:.4f}')


#-----


#linear regression
#2D Tensor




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
# training_data = datasets.FashionMNIST(
#     root="data",
#     train=True,
#     download=True,
#     transform=ToTensor(),
# )


# # Download test data from open datasets.
# test_data = datasets.FashionMNIST(
#     root="data",
#     train=False,
#     download=True,
#     transform=ToTensor(),
# )




# batch_size = 64
# # Create data loaders.
# train_dataloader = DataLoader(training_data, batch_size=batch_size)
# test_dataloader = DataLoader(test_data, batch_size=batch_size)






# # Define model
# class NeuralNetwork(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.flatten = nn.Flatten()
#         self.linear_relu_stack = nn.Sequential(
#             nn.Linear(28*28, 512),
#             nn.ReLU(),
#             nn.Linear(512, 512),
#             nn.ReLU(),
#             nn.Linear(256, 10)
#         )


#     def forward(self, x):
#         x = self.flatten(x)
#         logits = self.linear_relu_stack(x)
#         return logits


# model = NeuralNetwork().to(device)
# # print(model)






# loss_fn = nn.CrossEntropyLoss()
# optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)




# def train(dataloader, model, loss_fn, optimizer):
#     size = len(dataloader.dataset)
#     model.train()
#     for batch, (X, y) in enumerate(dataloader):
#         X, y = X.to(device), y.to(device)


#         # Compute prediction error
#         pred = model(X)
#         loss = loss_fn(pred, y)


#         # Backpropagation
#         loss.backward()
#         optimizer.step()
#         optimizer.zero_grad()


#         if batch % 100 == 0:
#             loss, current = loss.item(), (batch + 1) * len(X)
#             print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")






# def test(dataloader, model, loss_fn):
#     size = len(dataloader.dataset)
#     num_batches = len(dataloader)
#     model.eval()
#     test_loss, correct = 0, 0
#     with torch.no_grad():
#         for X, y in dataloader:
#             X, y = X.to(device), y.to(device)
#             pred = model(X)
#             test_loss += loss_fn(pred, y).item()
#             correct += (pred.argmax(1) == y).type(torch.float).sum().item()
#     test_loss /= num_batches
#     correct /= size
#     print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")






# epochs = 30
# for t in range(epochs):
#     print(f"Epoch {t+1}\n-------------------------------")
#     train(train_dataloader, model, loss_fn, optimizer)
#     test(test_dataloader, model, loss_fn)
# print("Done!")
# training_data = datasets.FashionMNIST(
#     root="data",
#     train=True,
#     download=True,
#     transform=ToTensor(),
# )


# # Download test data from open datasets.
# test_data = datasets.FashionMNIST(
#     root="data",
#     train=False,
#     download=True,
#     transform=ToTensor(),
# )




# batch_size = 64
# # Create data loaders.
# train_dataloader = DataLoader(training_data, batch_size=batch_size)
# test_dataloader = DataLoader(test_data, batch_size=batch_size)






# # Define model
# class NeuralNetwork(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.flatten = nn.Flatten()
#         self.linear_relu_stack = nn.Sequential(
#             nn.Linear(28*28, 512),
#             nn.ReLU(),
#             nn.Linear(512, 512),
#             nn.ReLU(),
#             nn.Linear(256, 10)
#         )


#     def forward(self, x):
#         x = self.flatten(x)
#         logits = self.linear_relu_stack(x)
#         return logits


# model = NeuralNetwork().to(device)
# # print(model)






# loss_fn = nn.CrossEntropyLoss()
# optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)




# def train(dataloader, model, loss_fn, optimizer):
#     size = len(dataloader.dataset)
#     model.train()
#     for batch, (X, y) in enumerate(dataloader):
#         X, y = X.to(device), y.to(device)


#         # Compute prediction error
#         pred = model(X)
#         loss = loss_fn(pred, y)


#         # Backpropagation
#         loss.backward()
#         optimizer.step()
#         optimizer.zero_grad()


#         if batch % 100 == 0:
#             loss, current = loss.item(), (batch + 1) * len(X)
#             print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")






# def test(dataloader, model, loss_fn):
#     size = len(dataloader.dataset)
#     num_batches = len(dataloader)
#     model.eval()
#     test_loss, correct = 0, 0
#     with torch.no_grad():
#         for X, y in dataloader:
#             X, y = X.to(device), y.to(device)
#             pred = model(X)
#             test_loss += loss_fn(pred, y).item()
#             correct += (pred.argmax(1) == y).type(torch.float).sum().item()
#     test_loss /= num_batches
#     correct /= size
#     print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")






# epochs = 30
# for t in range(epochs):
#     print(f"Epoch {t+1}\n-------------------------------")
#     train(train_dataloader, model, loss_fn, optimizer)
#     test(test_dataloader, model, loss_fn)
# print("Done!")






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
