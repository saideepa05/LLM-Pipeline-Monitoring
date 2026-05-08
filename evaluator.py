import numpy as np
from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import json

class Evaluator:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()

    def get_embedding(self, text):
        return self.embeddings.embed_query(text)

    def calculate_similarity(self, text1, text2):
        """Calculates cosine similarity between two texts."""
        emb1 = np.array(self.get_embedding(text1)).reshape(1, -1)
        emb2 = np.array(self.get_embedding(text2)).reshape(1, -1)
        return float(cosine_similarity(emb1, emb2)[0][0])

    def evaluate_groundedness(self, context, response):
        """Simple check: Does the response contain keywords from context?"""
        # In a real system, we'd use an LLM or an NLI model.
        # For this prototype, we'll use a semantic similarity between response and context.
        return self.calculate_similarity(context, response)

    def evaluate_offline(self, validation_data, pipeline):
        """Runs the pipeline on a validation set and returns results."""
        results = []
        for index, row in validation_data.iterrows():
            record = pipeline.run(row['question'])
            
            # 1. Similarity to expected answer
            sim_score = self.calculate_similarity(record['response'], row['expected_answer'])
            
            # 2. Groundedness (Similarity to retrieved context)
            groundedness = self.evaluate_groundedness(record['context'], record['response'])
            
            record['similarity_score'] = round(sim_score, 3)
            record['groundedness_score'] = round(groundedness, 3)
            record['pass'] = sim_score > 0.85 and record['status'] == 'success'
            results.append(record)
        
        return results

if __name__ == "__main__":
    evaluator = Evaluator()
    s = evaluator.calculate_similarity("The return policy is 30 days.", "You can return it in a month.")
    print(f"Similarity: {s}")
    # Target 0.85+ for high similarity
