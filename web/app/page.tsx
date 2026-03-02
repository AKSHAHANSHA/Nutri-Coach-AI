'use client'

import { useState, useRef } from 'react'
import { useRouter } from 'next/navigation'

export default function Home() {
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [currentView, setCurrentView] = useState('login')
  const [user, setUser] = useState<any>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const router = useRouter()

  const handleImageUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) return

    setIsAnalyzing(true)

    // Read file as base64 so it can be sent to the backend
    const reader = new FileReader()
    reader.onload = async (e) => {
      try {
        const base64 = e.target?.result as string
        const res = await fetch('http://localhost:5001/api/recognize_face', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({ image: base64 }),
        })

        if (!res.ok) throw new Error(await res.text())

        const data = await res.json()

        if (data.success) {
          setUser(data.user)
          setCurrentView('dashboard')
        } else {
          alert('Face recognition failed')
        }
      } catch (err) {
        console.error(err)
        alert('Face recognition failed')
      } finally {
        setIsAnalyzing(false)
      }
    }
    reader.readAsDataURL(file)
  }

  const handleCameraClick = () => {
    // Trigger hidden file input as a simple camera alternative (mobile browsers)
    fileInputRef.current?.click()
  }

  const navigateToAnalyze = () => {
    router.push('/analyze')
  }

  if (currentView === 'dashboard') {
    return (
      <div className="min-h-screen bg-gradient-to-br from-slate-50 via-green-50 to-blue-50 p-8">
        <div className="max-w-6xl mx-auto">
          <header className="bg-white/80 backdrop-blur-xl shadow-sm border-b border-white/20 rounded-2xl p-6 mb-8">
            <div className="flex justify-between items-center">
              <div className="flex items-center gap-4">
                <div className="bg-gradient-to-br from-green-100 to-emerald-200 w-12 h-12 rounded-2xl flex items-center justify-center shadow-lg">
                  🧠
                </div>
                <div>
                  <h1 className="text-2xl font-bold bg-gradient-to-r from-green-600 to-emerald-600 bg-clip-text text-transparent">
                    Nutri-Coach AI
                  </h1>
                  <p className="text-sm text-gray-600">Welcome back!</p>
                </div>
              </div>
              
              <div className="flex items-center gap-4">
                <div className="text-right">
                  <p className="font-semibold text-gray-900">{user?.name}</p>
                  <p className="text-sm text-gray-500">Age: {user?.age}, Weight: {user?.weight}kg</p>
                </div>
                <div className="w-12 h-12 bg-green-100 rounded-2xl flex items-center justify-center shadow-lg">
                  👤
                </div>
              </div>
            </div>
          </header>

          <div className="grid md:grid-cols-3 gap-6 mb-8">
            <div className="bg-gradient-to-r from-green-600 to-emerald-600 rounded-3xl p-8 text-white shadow-2xl">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h2 className="text-2xl font-bold mb-2">Today's Calories</h2>
                  <p className="text-green-100">Great progress!</p>
                </div>
                📈
              </div>
              <div className="flex items-baseline gap-2">
                <span className="text-4xl font-bold">1,420</span>
                <span className="text-green-200">/ 2,200 kcal</span>
              </div>
              <div className="bg-white/20 rounded-full h-2 mt-4">
                <div className="bg-white rounded-full h-2" style={{ width: '65%' }}></div>
              </div>
            </div>
            
            <div className="bg-white/80 backdrop-blur-lg rounded-3xl p-8 shadow-lg border border-white/20">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h3 className="text-lg font-semibold text-gray-600">Steps Today</h3>
                  <p className="text-3xl font-bold text-gray-900">8,420</p>
                </div>
                🚶‍♂️
              </div>
              <p className="text-blue-600 font-medium">87% of goal</p>
            </div>
            
            <div className="bg-white/80 backdrop-blur-lg rounded-3xl p-8 shadow-lg border border-white/20">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h3 className="text-lg font-semibold text-gray-600">Health Score</h3>
                  <p className="text-3xl font-bold text-green-600">92</p>
                </div>
                ❤️
              </div>
              <p className="text-green-600 font-medium">Excellent</p>
            </div>
          </div>

          <div className="bg-white/80 backdrop-blur-lg rounded-3xl p-8 shadow-lg border border-white/20">
            <h3 className="text-xl font-bold mb-6 text-gray-900">Quick Actions</h3>
            <div className="grid md:grid-cols-3 gap-4">
              <button 
                onClick={navigateToAnalyze}
                className="bg-green-600 text-white py-4 px-6 rounded-2xl hover:bg-green-700 transition-all duration-300 font-medium shadow-lg hover:shadow-xl hover:scale-105 flex items-center justify-center gap-2"
              >
                📷 Analyze New Food
              </button>
              <button className="bg-blue-600 text-white py-4 px-6 rounded-2xl hover:bg-blue-700 transition-all duration-300 font-medium shadow-lg hover:shadow-xl hover:scale-105">
                📊 View Reports
              </button>
              <button className="bg-purple-600 text-white py-4 px-6 rounded-2xl hover:bg-purple-700 transition-all duration-300 font-medium shadow-lg hover:shadow-xl hover:scale-105">
                🎯 Set Goals
              </button>
            </div>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 via-green-50 to-blue-50 flex items-center justify-center p-4 relative">
      <div className="fixed inset-0 overflow-hidden pointer-events-none">
        <div className="absolute top-0 right-0 w-96 h-96 bg-gradient-to-br from-green-100 to-transparent rounded-full blur-3xl opacity-30 animate-pulse" />
        <div className="absolute bottom-0 left-0 w-96 h-96 bg-gradient-to-tr from-blue-100 to-transparent rounded-full blur-3xl opacity-30 animate-pulse" style={{ animationDelay: '2s' }} />
      </div>

      <div className="bg-white/80 backdrop-blur-2xl rounded-3xl shadow-2xl p-8 w-full max-w-md border border-white/20 relative z-10">
        <div className="text-center mb-8">
          <div className="bg-gradient-to-br from-green-100 to-emerald-200 w-20 h-20 rounded-3xl flex items-center justify-center mx-auto mb-6 shadow-lg">
            🧠
          </div>
          <h1 className="text-4xl font-bold bg-gradient-to-r from-green-600 to-emerald-600 bg-clip-text text-transparent mb-2">
            Nutri-Coach AI
          </h1>
          <p className="text-gray-600 font-medium">Advanced AI-Powered Nutrition</p>
          <div className="flex items-center justify-center gap-2 mt-2 text-sm text-gray-500">
            👁️ <span>Secure Face Recognition</span>
          </div>
        </div>

        {isAnalyzing ? (
          <div className="text-center py-8">
            <div className="relative w-12 h-12 mx-auto mb-4">
              <div className="absolute inset-0 border-4 border-green-200 rounded-full animate-spin" />
              <div className="absolute inset-0 border-4 border-t-green-600 border-r-green-600 rounded-full animate-spin" />
            </div>
            <p className="text-gray-700 font-medium mb-2">Recognizing your face...</p>
            <p className="text-sm text-gray-500">Using advanced CNN neural networks</p>
            <div className="bg-blue-50 rounded-2xl p-4 mt-4">
              <div className="flex items-center justify-center gap-2 text-blue-700">
                ✨ <span className="font-medium">AI Processing</span>
              </div>
            </div>
          </div>
        ) : (
          <div className="space-y-4 mb-6">
            <button
              onClick={handleCameraClick}
              className="w-full bg-gradient-to-r from-green-600 to-emerald-600 text-white py-4 px-6 rounded-2xl hover:from-green-700 hover:to-emerald-700 transition-all duration-300 flex items-center justify-center gap-3 font-medium shadow-lg hover:shadow-xl hover:scale-105"
            >
              📷 Use Camera ✨
            </button>
            
            <button
              onClick={() => fileInputRef.current?.click()}
              className="w-full bg-gradient-to-r from-blue-600 to-indigo-600 text-white py-4 px-6 rounded-2xl hover:from-blue-700 hover:to-indigo-700 transition-all duration-300 flex items-center justify-center gap-3 font-medium shadow-lg hover:shadow-xl hover:scale-105"
            >
              📤 Upload Photo
            </button>
            
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleImageUpload}
              className="hidden"
            />
            
            <div className="text-center mt-6">
              <p className="text-xs text-gray-500">
                Your privacy is protected. Face data is processed locally.
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}