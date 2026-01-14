Global_evaluation.py : Make evaluations for multiple OCR models. Give Global evaluation metrics (one whole word) and detailed per-word similarity scores. Can be run on different number of images.
The dataset must be in the following format:
- Images in a folder
- Corresponding labels in a folder (text files with the same name as the images, containing word_id,text,points,textline_id,region_id)

For TrOCR : The model folder path and the weights of the bounding box detection model must be specified in the code.
For DonutOCR : The model folder path must be specified in the code(Download it from https://huggingface.co/naver-clova-ix/donut-base).