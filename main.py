import streamlit as st
import tensorflow as tf
import numpy as np
from  PIL import Image
#for the model prediction
def model_prediction(image_sample):
    model = tf.keras.models.load_model('trained_tomaoe_disease_model.keras')
    image = tf.keras.preprocessing.image.load_img(image_sample, target_size=(128,128))#resize image to 128, 128
    input_arr = tf.keras.preprocessing.image.img_to_array(image) #convert single image into a batch because images were loaded in batches
    input_arr = np.array([input_arr]) #to convert array into a numpy array
    prediction = model.predict(input_arr)
    result_index = np.argmax(prediction)
    return result_index

#Design front end
#Side bar
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("select pages", ["Home", "About", "Disease Recognition"])

#Home page
if(app_mode == "Home"):
    st.header("Tomatoe Disease Recognition System")
    image_path = "tomatoes_bk1.png"
    image = Image.open(image_path)
    resized_image = image.resize((400, 200))
    st.image(resized_image, use_column_width = True)
    st.markdown("""
     Welcome to the Tomatoes Disease Recognition System! 🌿🔍
    
   Our goal is to effectively assist in the identification of tomatoes plant diseases. Our technology can identify any sign of 
    disease by anaylysis a plant image that you upload.

    ### How It Works
    1. **Upload Image:** Go to the **Disease Recognition** page and upload an image of a plant with suspected diseases.
    2. **Analysis:** Our system will process the image using advanced algorithms to identify potential diseases.
    3. **Results:** View the results and recommendations for further action.

    ### Why Choose Us?
    - **Accuracy:** Our system utilizes state-of-the-art machine learning techniques for accurate disease detection.
    - **User-Friendly:** Simple and intuitive interface for seamless user experience.
    - **Fast and Efficient:** Receive results in seconds, allowing for quick decision-making.

                """)
#About Page
elif(app_mode == "About"):
    st.header("About Us")
    st.markdown(
        """
        Our Tomato Disease Classification app leverages cutting-edge AI technology to help farmers and gardeners 
        quickly identify and manage diseases affecting tomato plants. By simply uploading a photo, users will receive 
        instant, accurate diagnoses that will display the disease. It was designed to improve crop 
        health and maximize yields, our app empowers users to make informed decisions, reducing losses and enhancing productivity. 
        Whether you're a small-scale gardener or a commercial farmer, our user-friendly
        app is a powerful tool for maintaining healthy tomato crops and promoting sustainable agricultural practices
        """
    )
    image_path = "tomatoes_bk2.png"
    st.image(image_path, use_column_width = True)
#Prediction Page
elif(app_mode == "Disease Recognition"):
    st.header("Disease Recognition")
    test_image = st.file_uploader("Choose an Image")
    if(st.button("Show Image")):
        st.image(test_image, use_column_width = True)
    #Predict Button
    if(st.button("Predict")):
     with st.spinner("Please wait..."):
        st.header("Classification")
   
        result_index = model_prediction(test_image)
        #Define the class names
        class_name = ['bacterial spot', 'early blight', 'healthy', 'late blight', 'leaf mold',
                        'mosaic virus', 'septoria spot', 'yellow leaf curl']
        st.success("Model Classification is:  {}".format(class_name[result_index]))
else:
    st.warning("This disease is yet to be added")
