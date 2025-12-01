import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from datasets import Dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import re
import joblib
import json

df = pd.read_csv("job_dataset.csv")

print(f"Dataset loaded: {len(df)} rows")
print(f"Columns: {df.columns.tolist()}\n")

df.drop_duplicates(inplace=True)

df = df[df['Title'].notna()]

df['skills'] = df['skills'].fillna('')

print(f"After cleaning: {len(df)} rows\n")


df['text'] = df['skills']


def clean_text(text):
    """Clean and normalize text"""
    text = str(text).lower()                        
    text = re.sub(r'[^\w\s,]', '', text)           
    text = re.sub(r'\s+', ' ', text).strip()        
    return text

df['text'] = df['text'].apply(clean_text)

df = df[df['text'].str.len() > 0]

print(f"After removing empty skills: {len(df)} rows\n")

print(" SAMPLE SKILLS BY ROLE ")
for role in df['Title'].unique()[:5]:  # Show first 5 roles
    sample = df[df['Title'] == role]['text'].iloc[0] if len(df[df['Title'] == role]) > 0 else ""
    print(f"{role}: {sample[:100]}")
print()

label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['Title'])

joblib.dump(label_encoder, "label_encoder.joblib")

print(f"Number of job categories: {len(label_encoder.classes_)}")
print(f"Categories: {label_encoder.classes_[:10]}...")  # Show first 10
print()

print("=== CLASS DISTRIBUTION ===")
role_counts = df['Title'].value_counts()
print(role_counts.head(10))
print()

min_samples = df['Title'].value_counts().min()

if min_samples >= 2:
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        df['text'], df['label'], test_size=0.2, stratify=df['label'], random_state=42
    )
else:
    print(" Warning: Some classes have only 1 sample. Using non-stratified split.")
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        df['text'], df['label'], test_size=0.2, random_state=42
    )

print(f"Training samples: {len(train_texts)}")
print(f"Testing samples: {len(test_texts)}\n")

tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')

train_encodings = tokenizer(
    list(train_texts), 
    truncation=True, 
    padding=True, 
    max_length=64  
)

test_encodings = tokenizer(
    list(test_texts), 
    truncation=True, 
    padding=True, 
    max_length=64
)

train_dataset = Dataset.from_dict({
    'input_ids': train_encodings['input_ids'],
    'attention_mask': train_encodings['attention_mask'],
    'labels': list(train_labels)
})

test_dataset = Dataset.from_dict({
    'input_ids': test_encodings['input_ids'],
    'attention_mask': test_encodings['attention_mask'],
    'labels': list(test_labels)
})

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-uncased',
    num_labels=len(label_encoder.classes_)
).to(device)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='weighted', zero_division=0
    )
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=64,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_dir='./logs',
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    logging_steps=50,
    warmup_steps=100,
    weight_decay=0.01,
    learning_rate=2e-5,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)


print("=" * 50)
print("Starting training...")
print("=" * 50)
trainer.train()

trainer.save_model("distilbert_job_classifier")
tokenizer.save_pretrained("distilbert_job_classifier")
print("\nModel saved to 'distilbert_job_classifier'\n")

print("=" * 50)
print("EVALUATION RESULTS")
print("=" * 50)

predictions = trainer.predict(test_dataset)
y_pred = np.argmax(predictions.predictions, axis=1)
y_true = list(test_labels)

all_labels = list(range(len(label_encoder.classes_)))

report = classification_report(
    y_true,
    y_pred,
    labels=all_labels,
    target_names=label_encoder.classes_,
    zero_division=0
)
print(report)

with open('classification_report.txt', 'w') as f:
    f.write(report)


cm = confusion_matrix(y_true, y_pred, labels=all_labels)

plt.figure(figsize=(16, 14))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_,
    cbar_kws={'label': 'Count'}
)

plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title('Confusion Matrix - Job Role Prediction Based on Skills', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n Confusion matrix saved as 'confusion_matrix.png'\n")


def predict_job_role(user_skills, top_k=3):

    cleaned_skills = clean_text(user_skills)
    
    inputs = tokenizer(
        cleaned_skills, 
        return_tensors='pt', 
        truncation=True, 
        padding=True, 
        max_length=64
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
    
    top_probs, top_indices = torch.topk(probs, k=min(top_k, len(label_encoder.classes_)))
    
    results = []
    for prob, idx in zip(top_probs, top_indices):
        results.append({
            'role': label_encoder.classes_[idx.item()],
            'probability': prob.item(),
            'confidence': 'High' if prob.item() > 0.7 else 'Medium' if prob.item() > 0.4 else 'Low'
        })
    
    return results

print("=" * 50)
print("TESTING INFERENCE WITH SAMPLE SKILLS")
print("=" * 50)

test_skills_examples = [
    "Python, Machine Learning, Data Analysis, SQL, Pandas",
    "Java, Spring Boot, REST API, Microservices, Docker",
    "JavaScript, React, HTML, CSS, Frontend Development",
    "Project Management, Agile, Scrum, Leadership, Communication",
    "AWS, DevOps, Kubernetes, CI/CD, Terraform"
]

for skills in test_skills_examples:
    print(f"\n📋 Input Skills: {skills}")
    predictions = predict_job_role(skills, top_k=3)
    print("   Predictions:")
    for i, pred in enumerate(predictions, 1):
        print(f"   {i}. {pred['role']:<30} {pred['probability']:.1%} ({pred['confidence']})")

metadata = {
    'model_type': 'DistilBERT',
    'num_categories': len(label_encoder.classes_),
    'categories': label_encoder.classes_.tolist(),
    'max_length': 64,
    'training_samples': len(train_texts),
    'test_samples': len(test_texts),
    'final_metrics': {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_score': precision_recall_fscore_support(y_true, y_pred, average='weighted')[2]
    }
}

with open('model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("\n✅ Model metadata saved to 'model_metadata.json'")
print("\n" + "=" * 50)
print("Training and evaluation complete!")
print("=" * 50)