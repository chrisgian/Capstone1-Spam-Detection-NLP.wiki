# Log of data wrangling steps:

## Prep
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

## Model
During this phase, I utilize LSI to to detect the relationships within documents and words. I then use LDA to do prediction and fit my model. 
* Perform latent semantic indexing using gensim
* Create a dependent and independent variable objets
    * create a "mask" which is an array of non-missing observations
    * apply "mask" to dependent and indepdent arrays
* use scikit-learn's Latent Dirichlet Allocation

## Test
Here I acquire some sample text messages, transform, and predict their category affiliation: ham or spam.
* check prediction accuracy by setting test to outcome and dividing by total object length
* create sample text messages in a new list object
    * apply stop words
    * lower strings
    * split the document into individual words 
    * create bag of words using previously defined dictionary
    * create term frequency inverse document frequency
    * create data frame and use lsi model to project query
    * use predict using lda object
