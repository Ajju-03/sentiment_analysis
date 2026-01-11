{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "374ff6d4-1ba8-45f5-a700-e47c540ae2c3",
   "metadata": {},
   "source": [
    "# Building a Prediction API"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "2d193d16-ecd5-40d8-8ec9-568dea3d9e57",
   "metadata": {},
   "source": [
    "**Introduction to ML Model Deployment using Flask**"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "4db2afb9-d771-4819-a909-b912cf8a3f27",
   "metadata": {},
   "source": [
    "**Import Flask Library**"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "2cce635c-47a3-4c2d-bb88-53caecb29112",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Requirement already satisfied: Flask in c:\\users\\g ajay kumar\\appdata\\local\\programs\\python\\python313\\lib\\site-packages (3.1.2)\n",
      "Requirement already satisfied: blinker>=1.9.0 in c:\\users\\g ajay kumar\\appdata\\local\\programs\\python\\python313\\lib\\site-packages (from Flask) (1.9.0)\n",
      "Requirement already satisfied: click>=8.1.3 in c:\\users\\g ajay kumar\\appdata\\local\\programs\\python\\python313\\lib\\site-packages (from Flask) (8.2.1)\n",
      "Requirement already satisfied: itsdangerous>=2.2.0 in c:\\users\\g ajay kumar\\appdata\\local\\programs\\python\\python313\\lib\\site-packages (from Flask) (2.2.0)\n",
      "Requirement already satisfied: jinja2>=3.1.2 in c:\\users\\g ajay kumar\\appdata\\local\\programs\\python\\python313\\lib\\site-packages (from Flask) (3.1.6)\n",
      "Requirement already satisfied: markupsafe>=2.1.1 in c:\\users\\g ajay kumar\\appdata\\local\\programs\\python\\python313\\lib\\site-packages (from Flask) (3.0.2)\n",
      "Requirement already satisfied: werkzeug>=3.1.0 in c:\\users\\g ajay kumar\\appdata\\local\\programs\\python\\python313\\lib\\site-packages (from Flask) (3.1.3)\n",
      "Requirement already satisfied: colorama in c:\\users\\g ajay kumar\\appdata\\local\\programs\\python\\python313\\lib\\site-packages (from click>=8.1.3->Flask) (0.4.6)\n"
     ]
    },
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "\n",
      "[notice] A new release of pip is available: 25.1.1 -> 25.2\n",
      "[notice] To update, run: python.exe -m pip install --upgrade pip\n"
     ]
    }
   ],
   "source": [
    "!pip install Flask"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 14,
   "id": "a2854600-6b26-4bba-a4a9-8a05a9adacdb",
   "metadata": {},
   "outputs": [],
   "source": [
    "from flask import Flask, request, jsonify\n",
    "import joblib\n",
    "import numpy as np\n",
    "import re"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 15,
   "id": "980185e8-1525-4e27-a5cd-73e5812050aa",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Model and Vectorizer loaded successfully\n"
     ]
    }
   ],
   "source": [
    "try :\n",
    "    model = joblib.load('lr_model.pk1')\n",
    "    vectorizer = joblib.load('tfidf_vectorizer.pk1')\n",
    "    print(\"Model and Vectorizer loaded successfully\")\n",
    "except FileNotFoundError:\n",
    "    print(\"Error: Model or vectorizer file not found. Make sure 'lr_model.pkl' and 'tfidf_vectorizer.pkl' are in the same directory as app.py.\")\n",
    "    model = None\n",
    "    vectorizer = None\n",
    "except Exception as e:\n",
    "    print(f\"An error occurred while loading the model/vectorizer: {e}\")\n",
    "    model = None\n",
    "    vectorizer = None    "
   ]
  },
  {
   "cell_type": "markdown",
   "id": "6e819378-25d9-492f-b4b6-48afed54238e",
   "metadata": {},
   "source": [
    "**Implement a Text Preprocessing Function in a Flask App**"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 16,
   "id": "16426654-be10-43ff-b253-34bf93b5f937",
   "metadata": {},
   "outputs": [],
   "source": [
    "from nltk.corpus import stopwords\n",
    "from nltk.stem import WordNetLemmatizer\n",
    "\n",
    "lemmatizer = WordNetLemmatizer()\n",
    "stop_words = set(stopwords.words('english'))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 17,
   "id": "6db010be-f72c-4eae-b7d0-a983b415c608",
   "metadata": {},
   "outputs": [],
   "source": [
    "def preprocess_text(text):\n",
    "\n",
    "    text = text.lower()\n",
    "    text = re.sub(r'<.*?>', '', text)\n",
    "    text = re.sub(r'[^a-zA-Z\\s]', '', text)\n",
    "    tokens = text.split()\n",
    "    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]\n",
    "    return ' '.join(cleaned_tokens)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 23,
   "id": "3c959f17-b299-43bc-b336-9dff17f7cfae",
   "metadata": {},
   "outputs": [],
   "source": [
    "app = Flask(__name__)\n",
    "@app.route('/predict', methods=['POST'])\n",
    "def predict():\n",
    "    try:\n",
    "        data = request.get_json()\n",
    "\n",
    "        if data is None:\n",
    "            return jsonify({'error': 'Invalid input: No JSON data received or content-type is not application/json.'}), 400\n",
    "    except Exception as e:\n",
    "        return jsonify({'error': f'An error occurred while parsing JSON: {str(e)}'}), 400    \n",
    "\n",
    "    review_text = data.get('review')\n",
    "    if not review_text or not isinstance(review_text, str) or not review_text.strip():\n",
    "        return jsonify({'error': 'The \"review\" field is missing, empty, or not a string.'}), 400\n",
    "\n",
    "    cleaned_text = preprocess_text(review_text)\n",
    "\n",
    "    try:\n",
    "        text_vector = vectorizer.transform([cleaned_text])\n",
    "    except Exception as e:\n",
    "        # Handle potential errors during the transformation step.\n",
    "        return jsonify({'error': f'An error occurred during text vectorization: {str(e)}'}), 500\n",
    "    try:\n",
    "        prediction = model.predict(text_vector)\n",
    "        # The output of .predict() is a NumPy array (e.g., array(['positive'])).\n",
    "        # We extract the actual string prediction from the first element of the array.\n",
    "        sentiment = prediction[0]\n",
    "    except Exception as e:\n",
    "        # Handle potential errors during the prediction step.\n",
    "        return jsonify({'error': f'An error occurred during model prediction: {str(e)}'}), 500    \n",
    "    \n",
    "    return jsonify({'sentiment': sentiment.title()}), 200   "
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 24,
   "id": "f79bbf5b-1ba8-4c81-90f1-15529e08157b",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      " * Serving Flask app '__main__'\n",
      " * Debug mode: on\n"
     ]
    },
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "WARNING: This is a development server. Do not use it in a production deployment. Use a production WSGI server instead.\n",
      " * Running on http://127.0.0.1:5000\n",
      "Press CTRL+C to quit\n",
      " * Restarting with watchdog (windowsapi)\n"
     ]
    },
    {
     "ename": "SystemExit",
     "evalue": "1",
     "output_type": "error",
     "traceback": [
      "An exception has occurred, use %tb to see the full traceback.\n",
      "\u001b[31mSystemExit\u001b[39m\u001b[31m:\u001b[39m 1\n"
     ]
    },
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "C:\\Users\\G Ajay kumar\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\IPython\\core\\interactiveshell.py:3707: UserWarning: To exit: use 'exit', 'quit', or Ctrl-D.\n",
      "  warn(\"To exit: use 'exit', 'quit', or Ctrl-D.\", stacklevel=1)\n"
     ]
    }
   ],
   "source": [
    "if __name__ == '__main__':\n",
    "    app.run(debug=True, port=5000)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "2ab261d1-f5b7-4d96-ac5e-433707b592c6",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "{'review': 'This movie was absolutely brilliant and the acting was superb!'}"
      ]
     },
     "execution_count": 11,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "{\n",
    "    \"review\": \"This movie was absolutely brilliant and the acting was superb!\"\n",
    "}"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "7a03845b-2950-45d7-bb9d-601d2d5f72d4",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
