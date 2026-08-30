Running the notebook 
pip install pandas numpy scikit-learn seaborn matplotlib
jupyter notebook car_price_prediction.ipynb

Running the app
After running the notebook it will generate a model. Make sure you run the below command to copy the model in the app folder:

cp model/car-price.model app/code/model/car-price.model

Then you can run it directly 
cd app/code
pip install -r requirements.txt
python app.py

Or run it with Docker:
cd app
docker compose up --build
