import os
import logging
import base64
import requests
from flask import Flask, render_template, request, jsonify
from PIL import Image
from io import BytesIO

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
        # Validate that HF_TOKEN is available
        if not HF_TOKEN:
            app.logger.error("HF_TOKEN not found in environment variables")
            return jsonify({
                'success': False, 
                'error': 'Hugging Face API token not configured. Please set HF_TOKEN in environment variables.'
            })

        # Get form data
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image file provided'})
        
        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({'success': False, 'error': 'No image file selected'})

        # Get age parameters
        try:
            source_age = int(request.form.get('source_age', 25))
            target_age = int(request.form.get('target_age', 60))
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': 'Invalid age values provided'})

        # Validate age ranges
        if not (1 <= source_age <= 100) or not (1 <= target_age <= 100):
            return jsonify({'success': False, 'error': 'Age values must be between 1 and 100'})

        # Validate image file
        try:
            # Read and validate image
            image_data = image_file.read()
            if len(image_data) == 0:
                return jsonify({'success': False, 'error': 'Empty image file'})
            
            # Verify it's a valid image
            img = Image.open(BytesIO(image_data))
            img.verify()
            
            # Convert to base64 for API
            image_b64 = base64.b64encode(image_data).decode('utf-8')
            
        except Exception as e:
            app.logger.error(f"Image validation error: {str(e)}")
            return jsonify({'success': False, 'error': 'Invalid image file. Please upload a valid image.'})

        # Prepare API request
        API_URL = "https://api-inference.huggingface.co/models/timroelofs123/face_re-aging"
        headers = {
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json"
        }
        
        # Determine image format
        image_format = image_file.content_type or 'image/jpeg'
        if not image_format.startswith('image/'):
            image_format = 'image/jpeg'
        
        payload = {
            "inputs": {
                "image": f"data:{image_format};base64,{image_b64}",
                "source_age": source_age,
                "target_age": target_age
            }
        }

        app.logger.info(f"Making API request to {API_URL}")
        app.logger.info(f"Processing age change: {source_age} -> {target_age}")

        # Make API request
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
            app.logger.info(f"API response status: {response.status_code}")
            
            if response.status_code == 200:
                # Process successful response
                result_image = response.content
                if len(result_image) == 0:
                    return jsonify({'success': False, 'error': 'Empty response from API'})
                
                result_b64 = base64.b64encode(result_image).decode('utf-8')
                
                return jsonify({
                    'success': True,
                    'result_image': f"data:image/jpeg;base64,{result_b64}",
                    'source_age': source_age,
                    'target_age': target_age
                })
            
            elif response.status_code == 503:
                return jsonify({
                    'success': False, 
                    'error': 'Model is currently loading. Please try again in a few moments.'
                })
            
            elif response.status_code == 401:
                return jsonify({
                    'success': False, 
                    'error': 'Invalid Hugging Face API token. Please check your configuration.'
                })
            
            elif response.status_code == 429:
                return jsonify({
                    'success': False, 
                    'error': 'API rate limit exceeded. Please try again later.'
                })
            
            else:
                app.logger.error(f"API error: {response.status_code} - {response.text}")
                return jsonify({
                    'success': False, 
                    'error': f'API request failed with status {response.status_code}. Please try again.'
                })
                
        except requests.exceptions.Timeout:
            return jsonify({
                'success': False, 
                'error': 'Request timed out. The model might be busy. Please try again.'
            })
        
        except requests.exceptions.ConnectionError:
            return jsonify({
                'success': False, 
                'error': 'Unable to connect to Hugging Face API. Please check your internet connection.'
            })
        
        except requests.exceptions.RequestException as e:
            app.logger.error(f"Request error: {str(e)}")
            return jsonify({
                'success': False, 
                'error': 'Network error occurred. Please try again.'
            })
            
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
