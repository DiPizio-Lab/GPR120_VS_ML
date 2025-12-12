import pandas as pd
from catboost import CatBoostClassifier

# === Parameters ===
input_file = "" # The input file should be the merged csv of all the part_* file of either the 5 Million dataset or the 55k dataset        
output_file = ""  # INSERT PATH TO OUTPUT FILE        
model_file = "model1.cbm"                      
chunksize = 10000                            
first_chunk = True                           

model = CatBoostClassifier() 
model.load_model(model_file)


df = pd.read_csv(input_file, chunksize=chunksize)

for chunk in df:
    
    bit_cols = [col for col in chunk.columns if col.startswith("bit_mol_")]
    X = chunk[bit_cols]


    chunk['predicted_label'] = model.predict(X)

    
    # chunk['predicted_proba'] = model.predict_proba(X)[:, 1] # If you want to also save the probability for the prediction

   
    chunk.to_csv(output_file, mode='a', index=False, header=first_chunk)
    first_chunk = False


print(f"Output file saved to: {output_file}")

