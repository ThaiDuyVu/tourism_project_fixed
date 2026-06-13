pip install -r requirements.txt

cd preprocessing
python clean.py

cd ../model
python apriori.py

cd ../web
python app.py
