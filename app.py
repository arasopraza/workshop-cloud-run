import pickle
from flask import Flask, request, jsonify

app = Flask(__name__)

# Load the model and scaling info
MODEL_PATH = 'shallot.pkl'
SCALING_INFO_PATH = 'scaling_info_shallot.pkl'

with open(MODEL_PATH, 'rb') as model_file:
    model = pickle.load(model_file)

with open(SCALING_INFO_PATH, 'rb') as scaling_file:
    scaling_info = pickle.load(scaling_file)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    x1 = data.get('rainfall')
    x2 = data.get('production')

    normal_curah = (x1 - scaling_info['curah_hujan_min']) / (scaling_info['curah_hujan_max'] - scaling_info['curah_hujan_min'])
    normal_produksi = (x2 - scaling_info['produksi_min']) / (scaling_info['produksi_max'] - scaling_info['produksi_min'])

    x = [[normal_curah, normal_produksi]]
    prediction = model.predict(x)

    return jsonify({"predict": prediction.tolist()})

# To run the app:
if __name__ == "__main__":
    app.run(debug=True)