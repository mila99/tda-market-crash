import yfinance as yf
import numpy as np
import pandas as pd
from ripser import ripser
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# scarico dati s&p
tk = "^GSPC"
df = yf.download(tk, start="2019-01-01", end="2024-01-01")

# calcolo ritorni logaritmici
p_oggi = df['Close']
p_ieri = df['Close'].shift(1)
df['rit'] = np.log(p_oggi / p_ieri)
df = df.dropna()

# TARGET 
# sommare i ritorni dei prossimi 5 giorni 
df['somma_5g'] = df['rit'].rolling(window=5).sum()
df['futuro_5g'] = df['somma_5g'].shift(-5)

# 1 se crash, 0 altrimenti
soglia = -0.02
df['target'] = (df['futuro_5g'] < soglia).astype(int)
df = df.dropna()

# TDA
def calc_omologia(fin_dati):
    dim = 3 # teorema di takens 3d
    
    nuvola = []
    
    # creo spazio 
    for i in range(len(fin_dati) - (dim - 1)):
        pt = [fin_dati[i], fin_dati[i+1], fin_dati[i+2]]
        nuvola.append(pt)
        
    nuvola = np.array(nuvola)
    if len(nuvola) < 3:
        return 0.0, 0.0
        
    # calcolo vietoris-rips fino a H1
    rips = ripser(nuvola, maxdim=1)['dgms']
    h0 = rips[0]
    h1 = rips[1]
    
    # vita h0
    s_h0 = 0
    for b, d in h0:
        if d != float('inf'):
            s_h0 += (d - b)
            
    # h1 
    s_h1 = 0
    for b, d in h1:
        s_h1 += (d - b)
            
    return s_h0, s_h1

rit = df['rit'].values
N = len(rit)
 
lista_h0 = [0.0] * N
lista_h1 = [0.0] * N

print("computing TDA...")

# ciclo dal giorno 20 in poi
for i in range(20, N):
    fin = rit[i-20 : i]
    lista_h0[i], lista_h1[i] = calc_omologia(fin)

df['tda_h0'] = lista_h0
df['tda_h1'] = lista_h1

# ML
print("alleno rf...")

X = df[['rit', 'tda_h0', 'tda_h1']][20:]
y = df['target'][20:]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, shuffle=False)

# random forest base
rf = RandomForestClassifier(n_estimators=100, random_state=43, class_weight='balanced')
rf.fit(X_tr, y_tr)

pred = rf.predict(X_te)

print("\n-- REPORT --")
print(classification_report(y_te, pred, target_names=['ok', 'crash']))