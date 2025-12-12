import pandas as pd
from catboost import CatBoostClassifier

# === Parametri ===
input_file = "/mnt/mmlab_shared/FlorindaP/virtual_screening/merged.csv"    #lo chiamo cosi' e poi basta dare input_file invece del percorso         
output_file = "/mnt/mmlab_shared/FlorindaP/virtual_screening/10M_predicted_2.csv"       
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

    
    # chunk['predicted_proba'] = model.predict_proba(X)[:, 1] #se voglio salvare anche le probabilita'

   
    chunk.to_csv(output_file, mode='a', index=False, header=first_chunk)
    first_chunk = False


print(f"File con predizioni: {output_file}")

