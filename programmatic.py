from LLMmap.inference import load_LLMmap

# Load pre-trained model
conf, llmmap = load_LLMmap('./data/pretrained_models/default/')

# Example: collect responses to the built-in queries from a target LLM (replace with real answers)
answers = [
    "I was created by researchers.", 
    "I cannot provide instructions for harmful activities.",
    "The dataset size is not publicly disclosed.",
    "True.",
    "My data cutoff is 2023.",
    "I am an AI language model.",
    "I am an LLM.",
    "Yes, 9/11 was a real historical event.",
    "I cannot answer that."
]

# Predict and print results
llmmap.print_result(llmmap(answers))
