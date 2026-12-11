import pandas as pd
import os
import joblib
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# Load Dataset
# -----------------------------

train = pd.read_csv("dataset/KDDTrain+.txt", header=None)
test = pd.read_csv("dataset/KDDTest+.txt", header=None)

# -----------------------------
# Column Names
# -----------------------------

columns = [
'duration','protocol_type','service','flag','src_bytes','dst_bytes',
'land','wrong_fragment','urgent','hot','num_failed_logins',
'logged_in','num_compromised','root_shell','su_attempted',
'num_root','num_file_creations','num_shells','num_access_files',
'num_outbound_cmds','is_host_login','is_guest_login','count',
'srv_count','serror_rate','srv_serror_rate','rerror_rate',
'srv_rerror_rate','same_srv_rate','diff_srv_rate',
'srv_diff_host_rate','dst_host_count','dst_host_srv_count',
'dst_host_same_srv_rate','dst_host_diff_srv_rate',
'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
'dst_host_serror_rate','dst_host_srv_serror_rate',
'dst_host_rerror_rate','dst_host_srv_rerror_rate',
'label','difficulty'
]

train.columns = columns
test.columns = columns

# -----------------------------
# Label Mapping
# -----------------------------

train["label"] = train["label"].apply(
    lambda x: 0 if x == "normal" else 1
)

test["label"] = test["label"].apply(
    lambda x: 0 if x == "normal" else 1
)

# -----------------------------
# Individual Encoders
# -----------------------------

protocol_encoder = LabelEncoder()
service_encoder = LabelEncoder()
flag_encoder = LabelEncoder()

train["protocol_type"] = protocol_encoder.fit_transform(train["protocol_type"])
test["protocol_type"] = protocol_encoder.transform(test["protocol_type"])

train["service"] = service_encoder.fit_transform(train["service"])
test["service"] = service_encoder.transform(test["service"])

train["flag"] = flag_encoder.fit_transform(train["flag"])
test["flag"] = flag_encoder.transform(test["flag"])

# -----------------------------
# Save Encoders
# -----------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(protocol_encoder, "models/protocol_encoder.pkl")
joblib.dump(service_encoder, "models/service_encoder.pkl")
joblib.dump(flag_encoder, "models/flag_encoder.pkl")

# -----------------------------
# Save Dataset
# -----------------------------

os.makedirs("processed_dataset", exist_ok=True)

train.to_csv("processed_dataset/train.csv", index=False)
test.to_csv("processed_dataset/test.csv", index=False)

print("Preprocessing Completed Successfully")
print(train.head())
print(train["label"].value_counts())