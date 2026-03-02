// api/client.js - API client for communicating with backend
// Place this in your Next.js src/api/ or utils/ folder

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:5000/api';

class NutriCoachAPI {
  constructor() {
    this.baseURL = API_BASE_URL;
  }

  // Generic request method
  async request(endpoint, options = {}) {
    const url = `${this.baseURL}${endpoint}`;
    const config = {
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
      ...options,
    };

    try {
      const response = await fetch(url, config);
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || `HTTP error! status: ${response.status}`);
      }

      return data;
    } catch (error) {
      console.error(`API request failed: ${error.message}`);
      throw error;
    }
  }

  // Health check
  async healthCheck() {
    return this.request('/health');
  }

  // Face recognition
  async recognizeFace(imageData) {
    return this.request('/recognize_face', {
      method: 'POST',
      body: JSON.stringify({ image: imageData }),
    });
  }

  // Food analysis
  async analyzeFood(imageData, userData = {}) {
    return this.request('/analyze_food', {
      method: 'POST',
      body: JSON.stringify({ 
        image: imageData,
        user: userData 
      }),
    });
  }

  // Calorie prediction using LSTM
  async predictCalories(userHistory = [], userData = {}) {
    return this.request('/predict_calories', {
      method: 'POST',
      body: JSON.stringify({ 
        history: userHistory,
        user: userData 
      }),
    });
  }

  // Generate food image using GAN
  async generateFoodImage(foodType = 'random') {
    return this.request('/generate_food_image', {
      method: 'POST',
      body: JSON.stringify({ food_type: foodType }),
    });
  }

  // Get available food classes
  async getFoodClasses() {
    return this.request('/food_classes');
  }

  // Get user statistics
  async getUserStats(userId) {
    return this.request('/user_stats', {
      method: 'POST',
      body: JSON.stringify({ user_id: userId }),
    });
  }

  // Utility method to convert file to base64
  static fileToBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.readAsDataURL(file);
      reader.onload = () => resolve(reader.result);
      reader.onerror = error => reject(error);
    });
  }

  // Utility method to convert canvas to base64
  static canvasToBase64(canvas) {
    return canvas.toDataURL('image/jpeg', 0.8);
  }
}

// Export singleton instance
const apiClient = new NutriCoachAPI();

export default apiClient;

// Export specific methods for easier imports
export const {
  healthCheck,
  recognizeFace,
  analyzeFood,
  predictCalories,
  generateFoodImage,
  getFoodClasses,
  getUserStats,
} = apiClient;

// React hook for API calls with loading states
import { useState, useCallback } from 'react';

export const useAPI = () => {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const callAPI = useCallback(async (apiMethod, ...args) => {
    setLoading(true);
    setError(null);

    try {
      const result = await apiMethod(...args);
      setLoading(false);
      return result;
    } catch (err) {
      setError(err.message);
      setLoading(false);
      throw err;
    }
  }, []);

  return { callAPI, loading, error };
};

// Example usage in React component:
/*
import apiClient, { useAPI } from './api/client';

const MyComponent = () => {
  const { callAPI, loading, error } = useAPI();
  
  const handleFaceRecognition = async (imageFile) => {
    try {
      const imageData = await apiClient.fileToBase64(imageFile);
      const result = await callAPI(apiClient.recognizeFace, imageData);
      console.log('User recognized:', result.user);
    } catch (err) {
      console.error('Recognition failed:', err);
    }
  };

  return (
    <div>
      {loading && <p>Processing...</p>}
      {error && <p>Error: {error}</p>}
      // ... rest of component
    </div>
  );
};
*/