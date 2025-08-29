import os
import logging
import base64
import requests
from flask import Flask, render_template, request, jsonify
from PIL import Image
from io import BytesIO
from gradio_client import Client, handle_file

# Configure logging for debugging
logging.basicConfig(level=logging.DEBUG)

# Create Flask app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key")

# Hugging Face token from environment variables
HF_TOKEN = os.environ.get('HF_TOKEN')

@app.route('/')
def index():
    """Main page with the face re-aging interface"""
    return render_template('index.html')

@app.route('/age_face', methods=['POST'])
def age_face():
    """Process face re-aging request"""
    try:
        # Get form data
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image file provided'})
        
        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({'success': False, 'error': 'No image file selected'})

        # Note: We now use Gradio Client instead of direct API, so HF_TOKEN is not required
        app.logger.info(f"Face aging request received for image: {image_file.filename}")

        # Get age parameters
        try:
            source_age = int(request.form.get('source_age', 25))
            target_age = int(request.form.get('target_age', 60))
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': 'Invalid age values provided'})

        # Validate age ranges
        if not (1 <= source_age <= 100) or not (1 <= target_age <= 100):
            return jsonify({'success': False, 'error': 'Age values must be between 1 and 100'})

        # Save uploaded file temporarily
        import tempfile
        temp_file = None
        try:
            # Create temporary file for the uploaded image
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
            image_file.seek(0)  # Reset file pointer
            image_data = image_file.read()
            
            if len(image_data) == 0:
                return jsonify({'success': False, 'error': 'Empty image file'})
            
            # Verify it's a valid image
            img = Image.open(BytesIO(image_data))
            img.verify()
            
            # Save to temporary file
            temp_file.write(image_data)
            temp_file.close()

            app.logger.info(f"Processing age change: {source_age} -> {target_age}")
            app.logger.info(f"Using Gradio client to connect to Face Aging service")

            # Use Gradio Client to connect to the Face Aging space
            client = Client("Robys01/Face-Aging")
            
            # Call the face aging function
            result = client.predict(
                image_path=handle_file(temp_file.name),
                source_age=source_age,
                target_age=target_age,
                api_name="/predict"
            )
            
            app.logger.info(f"Gradio client response received: {type(result)}")
            
            # Read the result image and convert to base64
            # The result is a dict with 'path' key containing the file path
            if result and isinstance(result, dict) and 'path' in result:
                result_path = result['path']
                app.logger.info(f"Result image path: {result_path}")
                
                if os.path.exists(result_path):
                    with open(result_path, 'rb') as result_file:
                        result_image_data = result_file.read()
                        result_b64 = base64.b64encode(result_image_data).decode('utf-8')
                        
                        return jsonify({
                            'success': True,
                            'result_image': f"data:image/jpeg;base64,{result_b64}",
                            'source_age': source_age,
                            'target_age': target_age
                        })
                else:
                    app.logger.error(f"Result file does not exist: {result_path}")
                    return jsonify({
                        'success': False, 
                        'error': 'Result file not found. Please try again.'
                    })
            elif result and isinstance(result, str) and os.path.exists(result):
                # Fallback if result is a simple string path
                with open(result, 'rb') as result_file:
                    result_image_data = result_file.read()
                    result_b64 = base64.b64encode(result_image_data).decode('utf-8')
                    
                    return jsonify({
                        'success': True,
                        'result_image': f"data:image/jpeg;base64,{result_b64}",
                        'source_age': source_age,
                        'target_age': target_age
                    })
            else:
                app.logger.error(f"Unexpected result format: {result}")
                return jsonify({
                    'success': False, 
                    'error': 'Failed to process image. Please try again.'
                })
                
        except Exception as e:
            app.logger.error(f"Gradio client error: {str(e)}")
            return jsonify({
                'success': False, 
                'error': f'Face aging service error: {str(e)}. Please try again.'
            })
        
        finally:
            # Clean up temporary file
            if temp_file and os.path.exists(temp_file.name):
                try:
                    os.unlink(temp_file.name)
                except:
                    pass
            
    except Exception as e:
        app.logger.error(f"Unexpected error in age_face: {str(e)}")
        return jsonify({
            'success': False, 
            'error': 'An unexpected error occurred. Please try again.'
        })

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({
        'success': False, 
        'error': 'File too large. Please upload a smaller image (max 16MB).'
    }), 413

@app.errorhandler(500)
def internal_error(e):
    """Handle internal server errors"""
    app.logger.error(f"Internal server error: {str(e)}")
    return jsonify({
        'success': False, 
        'error': 'Internal server error. Please try again.'
    }), 500

if __name__ == '__main__':
    # Set maximum file size to 16MB
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
    
    # Run the app
    app.run(host='0.0.0.0', port=5000, debug=True)
