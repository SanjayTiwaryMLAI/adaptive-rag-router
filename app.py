import math
import logging
import re
from collections import Counter

# Configure logging for production-ready output
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("AdaptiveRAGRouter")

class AdaptiveRAGRouter:
    """
    Dynamically routes user queries to the most efficient execution path:
    1) Direct LLM Cache (Low complexity/entropy)
    2) Vector DB Search (Medium complexity/entropy)
    3) Agentic Workflow (High complexity/entropy/multi-hop)
    """
    def __init__(self):
        # Define statistical threshold boundaries for routing decisions
        self.cache_boundary = 1.8
        self.agentic_boundary = 4.5
        
        # Categorical intent keywords for heuristic modifiers
        self.intent_signatures = {
            "cache": [r"\bwhat is\b", r"\bdefine\b", r"\bwho is\b", r"\bhello\b"],
            "vector_db": [r"\bsearch\b", r"\bfind\b", r"\bdocument\b", r"\bwhere is\b"],
            "agentic": [r"\banalyze\b", r"\bsynthesize\b", r"\bcompare\b", r"\breason\b", r"\bwhy\b", r"\bevaluate\b"]
        }
        logger.info("Adaptive RAG Router initialized with statistical thresholds.")

    def _compute_semantic_entropy(self, tokens: list) -> float:
        """
        Computes a baseline semantic entropy using Shannon Entropy over token distributions.
        In a real environment, this might use logprobs from a lightweight embedding model.
        """
        if not tokens:
            return 0.0
        
        token_counts = Counter(tokens)
        total_tokens = len(tokens)
        
        # Shannon entropy: H(X) = -sum(p(x) * log2(p(x)))
        entropy = -sum((count / total_tokens) * math.log2(count / total_tokens) for count in token_counts.values())
        return entropy

    def extract_features(self, query: str) -> dict:
        """
        Extracts statistical features from the query:
        - Token distribution length
        - Semantic entropy
        - Categorical intent keywords
        """
        normalized_query = query.lower().strip()
        # Simple tokenization
        tokens = re.findall(r'\b\w+\b', normalized_query)
        token_length = len(tokens)
        
        entropy = self._compute_semantic_entropy(tokens)
        
        # Compute categorical intent matches
        intent_matches = {"cache": 0, "vector_db": 0, "agentic": 0}
        for category, patterns in self.intent_signatures.items():
            for pattern in patterns:
                if re.search(pattern, normalized_query):
                    intent_matches[category] += 1
        
        return {
            "token_length": token_length,
            "semantic_entropy": entropy,
            "intent_matches": intent_matches
        }

    def calculate_complexity_score(self, features: dict) -> float:
        """
        Projects query features into a complexity space to determine the routing boundary.
        """
        # Base complexity uses a log-scale of token length combined with entropy
        length_factor = math.log1p(features["token_length"]) * 0.5
        entropy_factor = features["semantic_entropy"] * 1.2
        
        score = length_factor + entropy_factor
        
        # Apply intent multipliers/modifiers based on categorical signatures
        if features["intent_matches"]["agentic"] > 0:
            score += 2.0  # Heavy penalty pushing towards agentic loop
        if features["intent_matches"]["cache"] > 0 and features["intent_matches"]["agentic"] == 0:
            score -= 1.0  # Reduction pulling towards cache
            
        return max(0.0, score)

    def route(self, query: str) -> str:
        """
        Executes the routing logic based on mathematical thresholds.
        """
        logger.info(f"Processing Query: '{query}'")
        features = self.extract_features(query)
        score = self.calculate_complexity_score(features)
        
        logger.info(f"Feature Extracted -> Length: {features['token_length']} | Entropy: {features['semantic_entropy']:.3f} | Score: {score:.3f}")
        
        if score < self.cache_boundary:
            return self._trigger_llm_cache(query)
        elif score < self.agentic_boundary:
            return self._trigger_vector_db(query)
        else:
            return self._trigger_agentic_workflow(query)

    def _trigger_llm_cache(self, query: str) -> str:
        logger.info("--> ROUTE: ⚡ Direct LLM Cache")
        return "Cache Hit: [Pre-computed deterministic response]"

    def _trigger_vector_db(self, query: str) -> str:
        logger.info("--> ROUTE: 🔍 Standard Embedding Vector DB")
        return "Vector DB: [Retrieved Top-K Documents + Generation]"

    def _trigger_agentic_workflow(self, query: str) -> str:
        logger.info("--> ROUTE: 🧠 Complex Iterative Agentic Workflow")
        return "Agentic Loop: [Chain of Thought -> Tool Use -> Synthesis]"

    def run_matrix_evaluation(self, queries: list):
        """
        Runs an evaluation matrix, commonly used to test routing accuracy boundaries.
        """
        logger.info("Starting Matrix Evaluation...\n")
        
        results = []
        for q in queries:
            route_taken = self.route(q)
            route_name = route_taken.split(":")[0].strip()
            results.append((q, route_name))
            print("-" * 60)
            
        # Render evaluation matrix using a clean layout
        print("\n" + "=" * 80)
        print(f"{'EVALUATION MATRIX RESULTS':^80}")
        print("=" * 80)
        print(f"{'Query Extract':<55} | {'Assigned Route Path':<20}")
        print("-" * 80)
        for q, route in results:
            # Truncate long queries to fit nicely in the matrix display
            display_q = q if len(q) < 52 else q[:49] + "..."
            print(f"{display_q:<55} | {route:<20}")
        print("=" * 80 + "\n")

if __name__ == "__main__":
    # Instantiate the Adaptive Router
    router = AdaptiveRAGRouter()
    
    # Matrix Evaluation Dataset
    evaluation_queries = [
        "Hello, what is the capital of Japan?", 
        "Define standard deviation.",
        "Find documents detailing the installation process for Kubernetes.",
        "Search for recent updates on semantic cache architectures.",
        "Analyze our Q3 financial reports, compare the user churn drift against Q2, and synthesize a strategy for Q4.",
        "Why is quantum gravity considered incompatible with general relativity? Evaluate multiple scientific theories."
    ]
    
    # Run the matrix evaluation instantly
    router.run_matrix_evaluation(evaluation_queries)