# Overview

This is a face re-aging web application built with Flask that allows users to upload facial images and modify the apparent age using AI-powered face transformation. The application leverages the Hugging Face API to process images through machine learning models, providing an intuitive web interface for users to experiment with age transformation effects on photographs.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Web Interface**: Pure HTML with Bootstrap for responsive design and Font Awesome for icons
- **Styling Strategy**: Uses Bootstrap's dark theme with custom CSS for upload areas and image display
- **User Interaction**: Drag-and-drop file upload with form-based age parameter controls
- **Responsive Design**: Grid-based layout that adapts to mobile devices

## Backend Architecture
- **Web Framework**: Flask application with template rendering and API endpoints
- **Request Processing**: RESTful API design with `/age_face` endpoint for image processing
- **Image Handling**: PIL (Python Imaging Library) for image processing and base64 encoding
- **Error Management**: Comprehensive logging and error response handling

## Authentication & Security
- **Session Management**: Flask session handling with configurable secret key
- **Environment Variables**: Secure token management through environment variables
- **Input Validation**: Form data validation for age parameters and file uploads

## AI Integration Architecture
- **External AI Service**: Hugging Face Inference API integration
- **Model Selection**: Uses `timroelofs123/face_re-aging` model for face transformation
- **Data Flow**: Image → Base64 encoding → API request → Processed result
- **Authentication**: Bearer token authentication with Hugging Face services

# External Dependencies

## Third-Party Services
- **Hugging Face API**: Primary AI service for face re-aging model inference
- **Bootstrap CDN**: Frontend styling framework (version with dark theme support)
- **Font Awesome CDN**: Icon library for user interface elements

## Python Libraries
- **Flask**: Web framework for application structure and routing
- **PIL (Pillow)**: Image processing and manipulation
- **requests**: HTTP client for API communication
- **base64**: Image encoding for API transmission

## Environment Requirements
- **HF_TOKEN**: Hugging Face API authentication token (required)
- **SESSION_SECRET**: Flask session security key (optional, defaults to development key)