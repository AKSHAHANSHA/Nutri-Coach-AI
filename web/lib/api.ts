// Simple API functions for backend communication
const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:5001'

export interface FoodAnalysisResponse {
  foodName: string
  confidence: number
  calories: number
  nutritionFacts: {
    protein: number
    carbs: number
    fat: number
    fiber: number
    sodium: number
    sugar: number
  }
  recommendation: {
    canConsume: boolean
    reason: string
    suggestion: string
    healthScore: number
  }
}

export async function analyzeFood(imageData: string): Promise<FoodAnalysisResponse> {
  try {
    const response = await fetch(`${API_BASE_URL}/api/analyze_food`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        image: imageData,
        user: {
          weight: 70,
          todayCalories: 1420
        }
      }),
    })

    if (!response.ok) {
      throw new Error(`Analysis failed: ${response.statusText}`)
    }

    const result = await response.json()
    return result
  } catch (error) {
    console.error('Food analysis error:', error)
    throw new Error('Failed to analyze food. Please check your backend connection.')
  }
}

export async function checkBackendHealth() {
  try {
    const response = await fetch(`${API_BASE_URL}/api/health`)
    return await response.json()
  } catch (error) {
    console.error('Backend health check failed:', error)
    return { status: 'offline' }
  }
}