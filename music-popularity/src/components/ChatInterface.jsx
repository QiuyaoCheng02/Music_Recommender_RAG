import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import './ChatInterface.css'; // We'll create this next

const ChatInterface = ({ onRecommend }) => {
  const [isOpen, setIsOpen] = useState(false);
  const [messages, setMessages] = useState([
    { role: 'system', content: 'Hi! I am your AI Music Assistant. Ask me anything about the songs!' }
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef(null);
  
  // Drag state
  const [position, setPosition] = useState(null); // Start null to let CSS handle default
  const [isDragging, setIsDragging] = useState(false);
  const [dragOffset, setDragOffset] = useState({ x: 0, y: 0 });
  const chatWindowRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isOpen]);

  // Drag handlers
  const handleMouseDown = (e) => {
    if (e.target.closest('.close-btn')) return; // Don't drag if clicking close
    setIsDragging(true);
    const rect = chatWindowRef.current.getBoundingClientRect();
    setDragOffset({
      x: e.clientX - rect.left,
      y: e.clientY - rect.top
    });
  };

  const handleMouseMove = (e) => {
    if (isDragging) {
      setPosition({
        x: e.clientX - dragOffset.x,
        y: e.clientY - dragOffset.y
      });
    }
  };

  const handleMouseUp = () => {
    setIsDragging(false);
  };

  useEffect(() => {
    if (isDragging) {
      window.addEventListener('mousemove', handleMouseMove);
      window.addEventListener('mouseup', handleMouseUp);
    } else {
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', handleMouseUp);
    }
    return () => {
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', handleMouseUp);
    };
  }, [isDragging]);

  const sendMessage = async () => {
    if (!input.trim()) return;

    const userMessage = { role: 'user', content: input };
    setMessages(prev => [...prev, userMessage]);
    setInput('');
    setIsLoading(true);

    try {
      const response = await axios.post('http://localhost:8000/chat', {
        query: userMessage.content
      });

      const songs = response.data.recommended_songs || [];
      
      const botMessage = {
        role: 'assistant',
        content: response.data.response,
        songs: songs
      };
      setMessages(prev => [...prev, botMessage]);
      
      // Update main app recommendations
      if (onRecommend && songs.length > 0) {
        onRecommend(songs);
      }
      
    } catch (error) {
      console.error("Chat error:", error);
      setMessages(prev => [...prev, { role: 'system', content: 'Sorry, something went wrong. Please try again.' }]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter') {
      sendMessage();
    }
  };

  return (
    <div className="chat-widget">
      {!isOpen && (
        <button className="chat-toggle-btn" onClick={() => setIsOpen(true)}>
          💬 AI Chat
        </button>
      )}

      {isOpen && (
        <div 
          className="chat-window" 
          ref={chatWindowRef}
          style={{ 
            left: position ? `${position.x}px` : 'auto', 
            top: position ? `${position.y}px` : 'auto',
            right: position ? 'auto' : '20px',
            bottom: position ? 'auto' : '20px',
            transform: 'none' 
          }}
        >
          <div className="chat-header" onMouseDown={handleMouseDown}>
            <h3>🎵 Music Assistant (Drag me)</h3>
            <button className="close-btn" onClick={() => setIsOpen(false)}>×</button>
          </div>
          
          <div className="chat-messages">
            {messages.map((msg, index) => (
              <div key={index} className={`message ${msg.role}`}>
                <div className="message-content">
                  {msg.content}
                  {/* We keep the songs in chat too, for context */}
                  {msg.songs && msg.songs.length > 0 && (
                    <div className="chat-songs">
                      {msg.songs.map((song, idx) => (
                        <div key={idx} className="chat-song-item">
                          <iframe 
                            style={{borderRadius: '12px'}} 
                            src={`https://open.spotify.com/embed/track/${song.track_id}?utm_source=generator`} 
                            width="100%" 
                            height="80" 
                            frameBorder="0" 
                            allowFullScreen="" 
                            allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture" 
                            loading="lazy"
                            title={`Chat Spotify Player ${idx}`}
                          ></iframe>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}
            {isLoading && <div className="message assistant"><div className="message-content">Thinking...</div></div>}
            <div ref={messagesEndRef} />
          </div>

          <div className="chat-input-area">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyPress={handleKeyPress}
              placeholder="Ask about songs..."
              disabled={isLoading}
            />
            <button onClick={sendMessage} disabled={isLoading || !input.trim()}>
              ➤
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

export default ChatInterface;
