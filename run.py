import numpy as np
import pickle

from neuralnetwork import Neural_network
from Drawer import DrawMatrixApp

''' Run this to check reliability of the trained network (network.pkl as the file)'''

def d(i,y):
    if i==y:
        return 1
    return 0

if __name__ == "__main__":
    with open("data_deep.pkl","rb") as file:
        n1 = pickle.load(file)
    for i in range(15):
        app = DrawMatrixApp()
        app.run()

        drawn_data = app.get_matrix()

        if drawn_data is not None:
            x = drawn_data.astype(np.float32) / 255.0
            x=np.fliplr(x)
            x=np.rot90(x, k=1,axes=(0, 1))
        
            x = x.reshape(-1, 1)

            probabilities = n1.output(x)

            prediction = int(np.argmax(probabilities))
            flat_probs = probabilities.flatten()

            confidence = float(flat_probs[prediction]) * 100

            print(f"Predicted Digit: {prediction} ({confidence:.2f}% confidence)")



