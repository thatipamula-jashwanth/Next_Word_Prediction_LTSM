import pandas as pd
import re

df = pd.read_csv('text.csv')
texts = df['text'].dropna().astype(str).tolist()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA_Z0-9\s]','',text)
    text = re.sub(r'\s+', ' ',text).strip()
    return text

texts = [clean_text(t) for t in texts]
print('example cleaned text',texts[:3])
cleaned_df = pd.DataFrame({'text':texts})
cleaned_df.to_csv('cleaned_text.csv',index=False)