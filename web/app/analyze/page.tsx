'use client'

import { useState, useRef, useCallback } from 'react'
import { Camera, Upload, ArrowLeft, Zap, CheckCircle, XCircle, BarChart3, Lightbulb, RefreshCw } from 'lucide-react'

interface NutritionFacts {
  protein: number
  carbs: number
  fat: number
  fiber: number
  sodium: number
  sugar: number
}

interface FoodAnalysisResult {
  foodName: string
  confidence: number
  calories: number
  nutritionFacts: NutritionFacts
  recommendation: {
    canConsume: boolean
    reason: string
    suggestion: string
    healthScore: number
  }
}

export default function AnalyzePage() {
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [analysisResult, setAnalysisResult] = useState<FoodAnalysisResult | null>(null)
  const [foodImage, setFoodImage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  
  const fileInputRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [cameraActive, setCameraActive] = useState(false)

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { width: 1280, height: 720 } 
      })
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        videoRef.current.play()
        setCameraActive(true)
      }
    } catch (err) {
      setError('Camera access denied. Please allow camera permissions.')
    }
  }

  const capturePhoto = () => {
    if (!videoRef.current || !canvasRef.current) return

    const canvas = canvasRef.current
    const video = videoRef.current
    const context = canvas.getContext('2d')!
    
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    context.drawImage(video, 0, 0)
    
    const imageData = canvas.toDataURL('image/jpeg', 0.9)
    setFoodImage(imageData)
    
    // Stop camera
    const stream = video.srcObject as MediaStream
    stream.getTracks().forEach(track => track.stop())
    setCameraActive(false)
    
    // Analyze the captured image
    analyzeFoodImage(imageData)
  }

  const handleImageUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (file) {
      const reader = new FileReader()
      reader.onload = (e) => {
        const imageData = e.target?.result as string
        setFoodImage(imageData)
        analyzeFoodImage(imageData)
      }
      reader.readAsDataURL(file)
    }
  }

  const analyzeFoodImage = async (imageData: string) => {
    setIsAnalyzing(true)
    setError(null)
    setAnalysisResult(null)

    try {
      // Call your backend API
      const response = await fetch('http://localhost:5001/api/analyze_food', {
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
      setAnalysisResult(result)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed. Please try again.')
    } finally {
      setIsAnalyzing(false)
    }
  }

  const resetAnalysis = () => {
    setFoodImage(null)
    setAnalysisResult(null)
    setError(null)
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 via-green-50 to-blue-50 p-4">
      <div className="max-w-6xl mx-auto">
        {/* Header */}
        <div className="flex items-center gap-4 mb-8">
          <button 
            onClick={() => window.history.back()}
            className="w-12 h-12 bg-white/80 backdrop-blur-lg rounded-2xl flex items-center justify-center shadow-lg hover:shadow-xl transition-all duration-300 hover:scale-105"
          >
            <ArrowLeft className="w-6 h-6 text-gray-600" />
          </button>
          <div>
            <h1 className="text-3xl font-bold bg-gradient-to-r from-green-600 to-emerald-600 bg-clip-text text-transparent">
              AI Food Analysis
            </h1>
            <p className="text-gray-600">Powered by Computer Vision & Machine Learning</p>
          </div>
        </div>

        <div className="grid lg:grid-cols-2 gap-8">
          {/* Image Capture Section */}
          <div className="bg-white/80 backdrop-blur-lg rounded-3xl p-8 shadow-lg border border-white/20">
            <h2 className="text-xl font-bold text-gray-900 mb-6">Capture Your Food</h2>
            
            {cameraActive ? (
              <div className="relative mb-6">
                <video 
                  ref={videoRef} 
                  className="w-full h-64 object-cover rounded-2xl shadow-lg"
                  autoPlay 
                  muted 
                  playsInline 
                />
                <div className="absolute inset-0 border-4 border-green-400 rounded-2xl animate-pulse pointer-events-none" />
                <div className="absolute top-4 left-4">
                  <div className="bg-green-500 text-white px-3 py-1 rounded-full text-sm font-medium flex items-center gap-2">
                    <div className="w-2 h-2 bg-white rounded-full animate-pulse" />
                    Live Camera
                  </div>
                </div>
                <button
                  onClick={capturePhoto}
                  className="absolute bottom-4 left-1/2 transform -translate-x-1/2 bg-white text-gray-900 px-6 py-3 rounded-2xl font-semibold shadow-lg hover:shadow-xl transition-all duration-300 hover:scale-105"
                >
                  📸 Capture & Analyze
                </button>
              </div>
            ) : foodImage ? (
              <div className="relative mb-6">
                <img 
                  src={foodImage} 
                  alt="Food to analyze" 
                  className="w-full h-64 object-cover rounded-2xl shadow-lg"
                />
                {isAnalyzing && (
                  <div className="absolute inset-0 bg-black/50 rounded-2xl flex items-center justify-center">
                    <div className="bg-white rounded-2xl p-6 text-center">
                      <div className="w-8 h-8 border-4 border-green-200 border-t-green-600 rounded-full animate-spin mx-auto mb-4" />
                      <p className="font-semibold text-gray-900">Analyzing food...</p>
                      <p className="text-sm text-gray-600 mt-2">Using CNN + AI models</p>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="border-2 border-dashed border-gray-300 rounded-2xl p-12 text-center mb-6 hover:border-green-400 transition-colors">
                <div className="w-16 h-16 bg-gray-100 rounded-2xl flex items-center justify-center mx-auto mb-4">
                  🍽️
                </div>
                <p className="text-gray-600 mb-4">Take or upload a photo of your food</p>
                <p className="text-sm text-gray-500">AI will analyze nutrition content instantly</p>
              </div>
            )}

            <div className="grid grid-cols-2 gap-4">
              <button
                onClick={startCamera}
                disabled={isAnalyzing}
                className="bg-green-600 text-white py-4 px-6 rounded-2xl hover:bg-green-700 transition-all duration-300 font-medium shadow-lg hover:shadow-xl hover:scale-105 disabled:opacity-50 flex items-center justify-center gap-2"
              >
                <Camera className="w-5 h-5" />
                Use Camera
              </button>
              <button
                onClick={() => fileInputRef.current?.click()}
                disabled={isAnalyzing}
                className="bg-blue-600 text-white py-4 px-6 rounded-2xl hover:bg-blue-700 transition-all duration-300 font-medium shadow-lg hover:shadow-xl hover:scale-105 disabled:opacity-50 flex items-center justify-center gap-2"
              >
                <Upload className="w-5 h-5" />
                Upload Photo
              </button>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleImageUpload}
              className="hidden"
            />

            {(foodImage && !isAnalyzing) && (
              <button
                onClick={resetAnalysis}
                className="w-full mt-4 bg-gray-500 text-white py-3 px-4 rounded-2xl hover:bg-gray-600 transition-all duration-300 font-medium flex items-center justify-center gap-2"
              >
                <RefreshCw className="w-5 h-5" />
                Analyze Another
              </button>
            )}
          </div>

          {/* Analysis Results Section */}
          <div className="bg-white/80 backdrop-blur-lg rounded-3xl p-8 shadow-lg border border-white/20">
            <h2 className="text-xl font-bold text-gray-900 mb-6">Analysis Results</h2>
            
            {error ? (
              <div className="bg-red-50 border border-red-200 rounded-2xl p-6 text-center">
                <XCircle className="w-12 h-12 text-red-500 mx-auto mb-4" />
                <p className="text-red-800 font-medium mb-2">Analysis Failed</p>
                <p className="text-red-600 text-sm">{error}</p>
              </div>
            ) : isAnalyzing ? (
              <div className="text-center py-12">
                <div className="w-12 h-12 border-4 border-green-200 border-t-green-600 rounded-full animate-spin mx-auto mb-6" />
                <p className="text-gray-700 font-medium mb-2">Analyzing your food...</p>
                <p className="text-sm text-gray-500 mb-6">This may take a few moments</p>
                
                <div className="bg-blue-50 rounded-2xl p-6">
                  <div className="flex items-center justify-center gap-3 text-blue-700 mb-4">
                    <Zap className="w-6 h-6 animate-pulse" />
                    <span className="font-semibold">AI Processing Steps</span>
                  </div>
                  <div className="space-y-2 text-left">
                    <div className="flex items-center gap-2 text-blue-600">
                      <CheckCircle className="w-4 h-4" />
                      <span className="text-sm">Image preprocessing complete</span>
                    </div>
                    <div className="flex items-center gap-2 text-blue-600">
                      <div className="w-4 h-4 border-2 border-blue-600 border-t-transparent rounded-full animate-spin" />
                      <span className="text-sm">CNN food recognition in progress</span>
                    </div>
                    <div className="flex items-center gap-2 text-gray-400">
                      <div className="w-4 h-4 rounded-full border-2 border-gray-300" />
                      <span className="text-sm">Calorie calculation pending</span>
                    </div>
                  </div>
                </div>
              </div>
            ) : analysisResult ? (
              <div className="space-y-6">
                {/* Food Identification */}
                <div className="bg-gray-50 rounded-2xl p-6">
                  <div className="flex items-center justify-between mb-4">
                    <h3 className="text-xl font-bold text-gray-900">{analysisResult.foodName}</h3>
                    <div className="flex items-center gap-2">
                      <div className="w-3 h-3 bg-green-500 rounded-full" />
                      <span className="text-sm text-gray-600 font-medium">
                        {(analysisResult.confidence * 100).toFixed(1)}% confidence
                      </span>
                    </div>
                  </div>
                  <div className="text-4xl font-bold text-green-600 mb-2">
                    {analysisResult.calories} calories
                  </div>
                  <div className="text-sm text-gray-600">
                    Per serving • Analyzed by AI
                  </div>
                </div>
                
                {/* Nutrition Facts */}
                <div className="bg-blue-50 rounded-2xl p-6">
                  <h4 className="font-bold text-blue-900 mb-4 flex items-center gap-2">
                    <BarChart3 className="w-5 h-5" />
                    Detailed Nutrition Facts
                  </h4>
                  <div className="grid grid-cols-2 gap-4">
                    {Object.entries(analysisResult.nutritionFacts).map(([key, value]) => (
                      <div key={key} className="text-center p-4 bg-white rounded-xl shadow-sm">
                        <div className="text-2xl font-bold text-gray-900">{value}g</div>
                        <div className="text-sm text-gray-600 capitalize">{key}</div>
                      </div>
                    ))}
                  </div>
                </div>
                
                {/* Health Recommendation */}
                <div className={`rounded-2xl p-6 ${
                  analysisResult.recommendation.canConsume ? 'bg-green-50' : 'bg-red-50'
                }`}>
                  <div className="flex items-center gap-3 mb-4">
                    {analysisResult.recommendation.canConsume ? (
                      <CheckCircle className="w-6 h-6 text-green-600" />
                    ) : (
                      <XCircle className="w-6 h-6 text-red-600" />
                    )}
                    <span className={`font-bold text-lg ${
                      analysisResult.recommendation.canConsume ? 'text-green-900' : 'text-red-900'
                    }`}>
                      {analysisResult.recommendation.canConsume ? 'Great Choice!' : 'Consider Alternatives'}
                    </span>
                    <div className="ml-auto">
                      <div className={`px-3 py-1 rounded-full text-sm font-medium ${
                        analysisResult.recommendation.healthScore >= 80 ? 'bg-green-200 text-green-800' :
                        analysisResult.recommendation.healthScore >= 60 ? 'bg-yellow-200 text-yellow-800' :
                        'bg-red-200 text-red-800'
                      }`}>
                        Health Score: {analysisResult.recommendation.healthScore}/100
                      </div>
                    </div>
                  </div>
                  
                  <p className={`mb-3 ${
                    analysisResult.recommendation.canConsume ? 'text-green-700' : 'text-red-700'
                  }`}>
                    {analysisResult.recommendation.reason}
                  </p>
                  
                  <div className={`p-4 rounded-xl border-2 ${
                    analysisResult.recommendation.canConsume ? 'border-green-200 bg-white' : 'border-red-200 bg-white'
                  }`}>
                    <div className="flex items-start gap-2">
                      <Lightbulb className="w-5 h-5 text-blue-500 mt-0.5 flex-shrink-0" />
                      <div>
                        <p className="text-gray-700 font-medium mb-2">
                          AI Recommendation:
                        </p>
                        <p className="text-gray-700">
                          {analysisResult.recommendation.suggestion}
                        </p>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Action Buttons */}
                <div className="flex gap-4">
                  <button className="flex-1 bg-green-600 text-white py-4 px-6 rounded-2xl hover:bg-green-700 transition-all duration-300 font-medium shadow-lg hover:shadow-xl hover:scale-105">
                    📝 Add to Meal Log
                  </button>
                  <button 
                    onClick={resetAnalysis}
                    className="bg-gray-500 text-white py-4 px-6 rounded-2xl hover:bg-gray-600 transition-all duration-300 font-medium shadow-lg hover:shadow-xl hover:scale-105"
                  >
                    🔄 Analyze Another
                  </button>
                </div>
              </div>
            ) : (
              <div className="text-center py-12">
                <div className="w-16 h-16 bg-gray-100 rounded-2xl flex items-center justify-center mx-auto mb-4">
                  🍽️
                </div>
                <p className="text-gray-600 mb-2">Ready to analyze your food</p>
                <p className="text-sm text-gray-500">Upload or capture an image to get started</p>
              </div>
            )}
          </div>
        </div>

        <canvas ref={canvasRef} className="hidden" />
      </div>
    </div>
  )
}