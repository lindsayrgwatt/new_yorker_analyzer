This directory contains four different apps:

1. A tool to label New Yorker PDFs as having ads or text in each column - get original New Yorker PDFs at their [archive](https://archives.newyorker.com/landing)
2. A neural network to predict, for each page in a New Yorker PDF, if the column is an ad or text
3. A tool to verify and fix the labels predicted in step 2
4. A tool to remove all the ads from a New Yorker PDF in a new, compact PDF

To run command 1:

Ask Antigravity to run the node app in the browser and choose "Label data"

To run command 2:

Place the New Yorker PDFs in the `inference` directory, and call `python run_inference.py`. A labeled json file will be created for each PDF in the `inference` directory.

To run command 3:

Ask Antigraviy to run the node app in the browser and choose "Verify labels"

To run command 4:

Run `python condense_articles.py` and every pdf/json pair in `inference` will be turned into a compressed article in `output`

Note: need to create two directories:

* `inference`
* `training_data` - populate with original PDFs and JSON training labels

Training labels will look like and are output of step 1 above:
```
{
  "1": {
    "isFullPageAd": false,
    "isFullPageText": false,
    "col1Ad": false,
    "col2Ad": true,
    "col3Ad": true,
    "col1Text": true,
    "col2Text": false,
    "col3Text": false
  },
  "2": {
    "isFullPageAd": false,
    "isFullPageText": false,
    "col1Ad": false,
    "col2Ad": true,
    "col3Ad": true,
    "col1Text": true,
    "col2Text": false,
    "col3Text": false
  },
```