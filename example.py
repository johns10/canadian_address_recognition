# Load the trained model
from flair.data import Sentence
from flair.models import SequenceTagger

model = SequenceTagger.load("./resources/taggers/canadian-ner-flair/best-model.pt")

# Example prediction
sentence = Sentence("My address is 123 Maple Street, Toronto, ON M5V 2T6, Canada")
model.predict(sentence)
print(sentence.to_dict(tag_type="ner"))
