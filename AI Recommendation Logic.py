import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class TechStackRecommender:
    """
    A Content-Based Filtering Recommendation Engine for Tech Stacks and Job Roles.
    """
    def __init__(self, data):
        # Load the dataset (simulating raw_skills.csv)
        self.df = pd.DataFrame(data)
        
        # Initialize the TF-IDF Vectorizer
        # This transforms textual skills into a numerical array (Vector Mapping)
        self.vectorizer = TfidfVectorizer()
        
        # Fit the vectorizer on the job roles to build our "vocabulary space"
        self.job_vectors = self.vectorizer.fit_transform(self.df['Required_Skills'])

    def recommend(self, user_inputs, top_n=3):
        """
        Executes the 4-step Ranking Pipeline: Ingestion, Scoring, Sorting, Filtering.
        """
        # STEP 1: INGESTION
        # The script accepts a minimum of three user inputs.
        # We join the user's array of skills into a single space-separated string.
        user_profile_string = " ".join(user_inputs)
        
        # Vectorize the user profile using the established vocabulary space
        user_vector = self.vectorizer.transform([user_profile_string])
        
        # STEP 2: SCORING
        # Calculate Cosine Similarity between the user vector and all job vectors
        # Returns an array of scores between 0 (Orthogonal) and 1 (Aligned)
        similarity_scores = cosine_similarity(user_vector, self.job_vectors).flatten()
        
        # Attach the scores back to our dataframe for easy manipulation
        self.df['Similarity_Score'] = similarity_scores
        
        # STEP 3: SORTING
        # Organize the dataset in descending order based on the calculated cosine scores
        sorted_matches = self.df.sort_values(by='Similarity_Score', ascending=False)
        
        # STEP 4: FILTERING
        # Prevent choice overload by truncating the output to a "Top-N" list
        top_matches = sorted_matches.head(top_n)
        
        return top_matches[['Job_Role', 'Similarity_Score']]

# ==========================================
# EXECUTION & TESTING
# ==========================================

if __name__ == "__main__":
    # Simulated 'raw_skills.csv' dataset
    mock_dataset = {
        'Job_Role': ['DevOps Engineer', 'Data Scientist', 'Backend Developer', 'Cloud Architect', 'Frontend Developer'],
        'Required_Skills': [
            'AWS Docker Kubernetes CI/CD Automation Linux',
            'Python SQL Machine Learning Data Analysis Statistics',
            'Java Python SQL APIs Microservices Nodejs',
            'AWS Cloud Automation Architecture Security Networking',
            'JavaScript HTML CSS React UI UX Web Design'
        ]
    }

    # Initialize the Matchmaker Engine
    engine = TechStackRecommender(mock_dataset)

    # Simulated User State (Minimum 3 inputs as required)
    user_skills = ["Python", "Cloud", "Automation"]
    print(f"User Input: {user_skills}\n")

    # Generate Recommendations
    results = engine.recommend(user_skills, top_n=3)
    
    print("--- TOP 3 RECOMMENDED CAREER PATHS ---")
    print(results.to_string(index=False))