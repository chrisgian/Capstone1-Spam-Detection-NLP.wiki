## Introduction
### Motivation: New forms of communications, Same Old Problems
New forms of communication spring up every day. The pace of technology has accelerated the growth of innovative new forms of communication. In recent years, we've seen the rise of new ways to meet new people and continue to connect with current and old friends. Even though the way we communicate has changed, one thing has stayed constant: Advertisers seek to harness these technologies to amplify their brand, product, or service. Strategically implemented, advertising strategies bring relevant information to consumers resulting in mutual benefits for the platform, advertisers, and the users. Left unchecked, a less savory form of advertisement may take root -- "Spam", an unwanted and often nefarious form of advertisement breaks terms of service agreements by using the platform in an unwanted manner and targets users with irrelevant ads, often time negatively impacting user experience. 

To ensure a positive user experience, building a spam deterrence strategy makes sense for any company facing this issue. This project highlights an example of using natural language processing to produce a single-line of defense in deterring spam. The goal is to build a spam detector trained using a combination of popular machine learning and natural language processing techniques. 

#### "The Client"
For this project, the hypothetical client is "Wocky Tocky" a voice and instant messenger platform. In recent months, the number of users have expanded beyond college campuses and flow into the mainstream use. In expected fashion, advertisers have approached the company in building relationships, yet spammers have also taken hold has the share of spam text messages have increased. In anticipation of rolling out official advertisements, the company hopes to tackle the problem of spam by taking the first step of identifying whether a given message is "Spam" (Unwanted advertisement) and which might be "Ham" (User-generated and terms of service compliant). 

#### Data
For this project, data from the "SMS Spam Collection Data Set" (compiled by Tiago Almeida of Federal University of Sao Carlos and  Jose Hidalgo of Optenet). For purposes of framing this capstone, we consider this data set as the one provided by the hypothetical client, "Wocky Tocky".

The data set contains 5,574 messages each tagged with a binary indicator for spam. Of the total messages, 754 or 13.4% is spam. 

This project's Jupyter Notebook is located [here](https://github.com/chrisgian/Capstone1-Spam-Detection-NLP/blob/master/sb_c1_nlp.ipynb).

# Approach
The problem is tackled in three phases:
1. Unsupervised learning through a dimension reduction technique called "latent semantic indexing" which considers documents, in this case text messages, and the words and ideas within. The reason the method is unsupervised is because its "goal" does not include classification labels such as "spam" or "human", but its goal is focused on working with the variance within the data. The method helps get around the problems of A. Polysemy, the idea that multiple ideas can be conveyed by a single term and also B. Synonymy, the idea that multiple terms can convey the same idea. 
In the case of Polysemy, let's consider the term "sick" which can be used to convey an illness such as in the following sentence "Joseph left the office early because he felt sick". The term can also be used more colloquially to mean "good" or "intense" such as in this example "Surfing that wave was such a sick experience bro!". 
In the case of synonymy, consider the word "sick" and "ill" both capture the same idea and can be used interchangeably, as in the example above: "Joseph left the office early because he felt ill". 
Latent Semantic Indexing tackles this problem by operating under the assumption that words with similar meaning will be utilized in similar documents. Therefore, words like "sick" and "ill" which both mean unhealthy will exist in similar contexts. 
To do this, we transform the dimensions of many words and documents into an n-dimension space. We call this the number of topics. As a baseline, I have chosen 300 topics. 

2. Use Linear Discriminant Analysis after LSI labels to classify based on the 300 dimensions for each of our text messages. The goal is classify each as "spam" or "human".

3. Tune the parameters, which include the following:
- stop words, a set of words to remove from each text message
- non-alphanumeric characters
- the number of topics to generate. 

# Findings
### Benchmark Model
Using the approach above, initial results are promising. But looking simply at accuracy is not enough. Consider the four scenarios that our model can detect:

1. True Positive: Wocky Tocky user, "Chris111" receives spam and our model detects it as "spam".
2. True Negative: Chris111 receives a message from a friend and the model detects "ham".
3. False Positive: Chris111 receives a message from his friend again, but this time the model detects "ham"
4. False Negative: Chris111 receives a message from a spammer, but this time the model lets it through into his inbox

The above four statements highlights that simply looking at accuracy, defined below may not be the most important. 
1. Accuracy: % of correctly predicted classes
- (True Positive + True Negative)/(True Positive + True Negative + False Positive + False Negatives)

Therefore, two additional measures of performance are stated below:

2. Precision: % of a particular class is actually that class
- (True Positive) / (True Positive + False Positive)
3. Recall: What is the % of the particular class that the model actually caught?
- (True Positive) / (True Positive + False Negative)

For Wocky Tocky, the class in question is Spam. Though, in the future Wocky Tocky may also want to consider the precision and recall measures defined for the Ham class as well. The reasoning for this is that it may be worth some spam going into user inboxes if this means that there will be a very rare chance of human messages being filtered as this could be very annoying and result in loss of trust in its product. 

In producing a benchmark, the model will consider:
- Reduction of the document term matrix into a 300 dimensions
- A custom stop words list (words we use that carry little meaning)
- Removing all symbols that are non-alphanumeric

Our initial results show that the model produces high accuracy in predicting class membership of Spam or Ham (96.7%). Focusing on the correct identification of spam, the model shows a benchmarks of 93% of "spam" detected was actually spam. But the model only caught 83% of total spam. 

![](https://github.com/chrisgian/Capstone1-Spam-Detection-NLP/blob/master/images/benchmark.PNG?raw=true)


### Improving Benchmark
Improvement of this model focuses on two areas:
A. Feature Selection
B. K Dimension Reduction during unsupervised learning

#### A. Feature Selection 
In feature selection, we select attributes, variables, or subsets of variables. In the case of this project, the feature selection focuses on assigning importance to words and symbols that exist in the text messages. Take for instance this text message: "I really want a cat for my birthday :)" The features that we might want to assign no value to might be "a" and "for". In our optimization we consider the following stop words ( words to assign zero value to) and stop symbols. 

Stop word cases:
1. Custom stop words: for a of the and to in or
2. Stop words from the "Natural Language Toolkit" (NLTK): [More Detail Here](http://www.nltk.org/book/ch02.html)
3. No stop words removed

Symbols:
1. All non-alpha numeric symbols
2. No Symbols removed

Given the above, the model is trained and a validation data set is run to compare against the benchmark using Custom Stop words and all symbols removed. 

![](https://raw.githubusercontent.com/chrisgian/Capstone1-Spam-Detection-NLP/master/images/tune_symbols_stopwords.PNG)
The results, looking at accuracy, precision, and recall show that custom stop words, without symbols performed the best. The performance gain is about .5%, 2%, and 1% respectively. 

### Tuning the number of topics
Choosing the number of dimensions is another parameter for tuning. Below I run 250 to 500 topics to see what kind of gains can be made. Gains seem to be very small at this point -- for example moving from 300 to 400 gives less than a .5% gain. Due to this and the variation that exists, I will continue to use 300 dimensions. 

![](https://github.com/chrisgian/Capstone1-Spam-Detection-NLP/blob/master/images/tuning_topics.PNG?raw=true)

### What's type of values can we expect to see in future text messages?
To get a sense of this -- I use re-sampling of the test samples by drawing and replacing 100 text messages in 10,000 iterations. This creates a sampling distribution of each of the key performance metrics. This means, for a client they should expect to see the following values for precision, accuracy, and recall. 

#### Accuracy:

![](https://github.com/chrisgian/Capstone1-Spam-Detection-NLP/blob/master/images/ci_acc.PNG?raw=true)

#### Recall: 
![](https://github.com/chrisgian/Capstone1-Spam-Detection-NLP/blob/master/images/ci_recall.PNG)

#### Precision: 
![](https://github.com/chrisgian/Capstone1-Spam-Detection-NLP/blob/master/images/ci_precision.PNG)

# Recommendations for further research
Even though we have done some initial parameter tuning, there is much more that can be done. I list a few possible extensions below that may improve the model's performance. 
1. Padding the number of cases of "spam" vs "human" in the data set. Because there's only about 18% spam-labeled data in the entire data set, it might be helpful to create a set of synthetic records to penalize the model's false positives. 
2. Variation in the sample isn't the only cause of estimates varying. To gain an understanding of the variance that occurs during training would provide a better idea of what values for accuracy, precision, and recall we can expect. 
3. Because the data set comes from multiple sources of text messages from all around the globe, it might be an interesting topic to look at how holding out text messages from certain geographies might perform on US-based text messages. For example, holding out text messages that originate from South East Asia. 