# Problem
For my first project, I want to focus on detecting whether an text message (SMS) is spam or not.
This example would be important for a client interested in detecting spam in text messages, but is not limited to this example. Any instance in which there are many documents that have a binary outcome variable can utilize this strategy. In this case, the task is to detect whether a text message is "spam" or "human" generated. 

This project's Jupyer Notebook is located [here](http://localhost:8890/notebooks/Desktop/git_code/Capstone1-Spam-Detection-NLP/sb_c1_nlp.ipynb#6.-Test-Model-on-Unseen-Data).

# Approach
The problem is tackled in three phases:
1. Unsupervised learning through a dimension reduction technique called "latent semantic indexing" which considers documents, in this case text messages, and the words and ideas within. The reason the method is unsupervised is because its "goal" does not include classification labels such as "spam" or "human", but its goal is focused on working with the variance within the data. The method helps get around the problems of A. Polysemy, the idea that multiple ideas can be conveyed by a single term and also B. Synonmy, the idea that multiple terms can convey the same idea. 
In the case of Polysemy, let's consider the term "sick" which can be used to convey an illness such as in the following sentence "Joseph left the office early because he felt sick". The term can also be used more colloquially to mean "good" or "intense" such as in this example "Surfing that wave was such a sick experience bro!". 
In the case of synonomy, consider the word "sick" and "ill" both capture the same idea and can be used interchangeably, as in the example above: "Joseph left the office early because he felt ill". 
Latent Semantic Indexing tackles this problem by operating under the assumption that words with similar meaning will be utilized in similar documents. Therefore, words like "sick" and "ill" which both mean unhealthy will exist in similar contexts. 
To do this, we transform the dimensions of many words and documents into an n-dimension space. We call this the number of topics. As a baseline, I have chosen 300 topics. 

2. Use Linear Discriminant Analysis after LSI labels to classify based on the 300 dimensions for each of our text messages. The goal is classify each as "spam" or "human".

3. Tune the parameters, which include the follwing:
- stopwords, a set of words to remove from each text message
- non-alphanumeric characters
- the number of topics to generate. 

# Findings
C
# Recommendations for further research
Summary
## 1
## 2
## 3