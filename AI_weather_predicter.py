import joblib
import numpy as np
model=joblib.load("Ai_model.pkl")
y=model.predict(np.array([[34.1,77,4.0,1041.3,3]]))
print(y)