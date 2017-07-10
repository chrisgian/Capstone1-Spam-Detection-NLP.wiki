## Problem: 
For my first project, I want to focus on detecting whether an text message (SMS) is spam or not. 

## Client:
The hypothetical client in this case is a firm that receives many text message based responses. This firm would find this research important as it holds high-volume of text message correspondences. Being able to identify, flag, spam can improve operational efficiency when it comes to serving their clientele. 

## Data Set Deep Dive:
* Fields and Information:
The data set includes two columns outcome, which takes the form of "Ham" indicating that a text message is human-generated and "spam" indicating that it is a spam. The other column, "Content" includes the actual raw text message itself. 

* Limitations / Questions
- What is the optimal number of topics to generate during the unsupervised section of the modeling? What model best predicts the outcomes?
- The data set is created from three sources: Grumbletext Web site, Department of Computer Science at the National University of Singapore, and Caroline Tag's PhD Thesis at the University of Birmingham, and SMS Spam Corpus v.0.1 Big -- are there differences that may affect my analysis in each of these datasets?
- Is there a difference in stop words across datasets?

* Cleaning / Wrangling Techniques
## Log of data wrangling steps:

#### Prep
During this stage, I will perform feature selection. This means choosing what type of stop words, and making various business rules as to which symbols are included or excluded. When I head into the model optimization phase, I may come back and include or exclude certain business rules as I benchmark efficiency. 

* Read Data in using read_table from pandas
* Feature Selection
    * acquire list of stopwords
    * Tokenize using list comprehension, becomes a list of lists
    * remove symbols using regular expression
    * join list of symbols into one string for regular expression use
    * Do frequency counts of words
* Create dictionary using gensim's document to bag of words function
    * test that in the bow that my stop words do not appear
* Create corpus
* Create the term frequency, inverse document frequency object
* Create functions to tidy up each of the above steps.


#### Model
During this phase, I utilize LSI to to detect the relationships within documents and words. I then use LDA to do prediction and fit my model. 
* Perform latent semantic indexing using gensim
* Create a dependent and independent variable objets
    * create a "mask" which is an array of non-missing observations
    * apply "mask" to dependent and indepdent arrays
* use scikit-learn's Latent Dirichlet Allocation

#### Test
Here I acquire some sample text messages, transform, and predict their category affiliation: ham or spam.
* check prediction accuracy by setting test to outcome and dividing by total object length
* Show additional measure of accuracy such as Recall and Precision 
* create sample text messages in a new list object
    * apply stop words
    * lower strings
    * split the document into individual words 
    * create bag of words using previously defined dictionary
    * create term frequency inverse document frequency
    * create data frame and use lsi model to project query (an unsupervised dimension reduction technique)
    * Supervised learning by using LDA fit in sci kit learn.
* Additional Data sets

Preliminary Exploration:
* Stopwords Analysis : Hypothesis Testing three stopword lists show that there is a statistically significant difference in all three sets where the mean frequency of stop word occurrences show up in spam messages much more than non-spam messages. An explanation of this may be due to the nature of SMS text messages as it is a short-form communication medium rather than more formal one. 
* Results of Exploration are located here:[SB Module 8.6: Exploring Data from Capstone](https://github.com/chrisgian/SB8-Statistical-Inference/blob/master/8.6%20-%20inference%20on%20capstone/8.6%20Apply%20inferential%20statistics%20to%20Capstone%20Project.ipynb)

## Approach:
* The Current Approach outlined above where I use LSI and LDA to fit the model yields a prediction accuracy of
- 97.7% for the unseen test data set
- 98% for the training data set
- 100% for an external self-generated data set
- Additional insights of creating confidence intervals for estimates: The goal of this is to see what range of values to expect if we draw additional samples from the population the data set was generated from. The results here show differences in accuracy, recall, and precision.  Where Recall shows the greatest measurement error.  

### Additional Approaches:
#### Unsupervised:
- Change feature selection where I remove or add features
- Because the indicators of Spam / Ham are skewed (13% Spam Texts), I could use methods to reweight the classes. For example, randomly generating new texts from spam texts to create equal classes. 
#### Supervised:
- Using other fit models such as Random Forest, Extreme Gradient Boosting, and Support Vector Machines


