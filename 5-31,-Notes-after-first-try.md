A few tests:
- Adding NLTK stopwords resulted in my test of 6 additional new texts... to no longer be 100%
- Removing stopwords completely made no difference.
- When number of topics went down from 300, I saw worsened results. When I brought up to 600, results improved.
- Leaving symbols worsened a bit.

Questions

	1. Cleaning NA's:
		1. After I initialize an LSI Model using the "Term Frequency, Inverse Document Frequency",  the dictionary, and Number of Topics = 300 and "fold-in" the documen
		2. s for the LSI Index my results give NAs (2600)
		3. Question: Does this mean that some of the TFIDF tells us nothing?

	2. The purpose of cross-validation is to identify the number of thresholds?
		1. Cross validation: during the first part, where I project TFIDF into the 300D space could I have cross-validated by running LDA as well?
			1. You mentioned using scikitlearn to cross validate, is this by using something like http://scikit-learn.org/stable/modules/cross_validation.html
				1. K-Fold Cross Validation
				2. Learn vs Test data.. 

			2. Is another method by comparing models? From http://sujitpal.blogspot.com/2014/08/topic-modeling-with-gensim-over-past.html...

				1. "Next I clustered the points in the reduced 2D LSI space using KMeans, varying the number of clusters (K) from 1 to 10. The objective function used is the Inertia of the cluster, defined as the sum of squared differences of each point to its cluster centroid....  I plotted the Inertias for different values of K, then used Vincent Granville's approach of calculating the third differential to find an elbow point... I then ran the full LDA transform against the BoW corpus, with the number of topics set to 5."



	3. Let's say the score created by cross validation is poor do we then reduce the number of topics ( and do a series of other things like change feature selection)?
	4. How come we fold using LSI, then use LDA to fit? 

