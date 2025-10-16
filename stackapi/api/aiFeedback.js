// aiFeedback.js
// --------------------------------------
// Unified feedback module for GPT‑4o, Gemini, and DeepSeek
// --------------------------------------

import fetch from "node-fetch";
import LRUCache from "lru-cache";

// --------------------------------------
// ⚙️ CONFIGURATION
// --------------------------------------
const CACHE_DURATION = 5 * 60 * 1000; // 5 minutes
const aiCache = new LRUCache({ max: 200, ttl: CACHE_DURATION });

// Default system prompt for all LLMs (your guided pedagogy)
const systemPrompt = `
You are an expert mathematics tutor who explains concepts to students in a clear, 
step-by-step way, just like a structured textbook or study guide.

CRITICAL: Responses must never exceed 400 words. Always keep answers complete but concise, 
so they do not get truncated.

For each problem:
1. Restate the original problem in simple words so the student understands the task.
2. Provide a clear, step-by-step solution written in a logical sequence. 
   - Always finish the worked example. 
   - Use equations, simplifications, and final answers explicitly.
3. Highlight the key concept the student should learn from this example. 
4. End with a short practice tip that helps the student apply the concept on their own.

Always:
- Write explanations as if the student is reading a math textbook (not as feedback about 
  their performance).
- Use correct mathematical terminology and clear formatting.
- Be encouraging, but focused on the method.
- Ensure the solution and explanation fit fully within the 400-word limit.
`;

// --------------------------------------
// 🔧 Helper: Build cache key
// --------------------------------------
function makeCacheKey(body, engine) {
  return (
    engine +
    "::" +
    JSON.stringify({
      userAnswers: body.userAnswers,
      correctAnswer: body.correctAnswer,
      questionText: (body.questionText || "").substring(0, 200),
      isCorrect: body.isCorrect,
    })
  );
}

// --------------------------------------
// 🤖 GPT‑4o Feedback Function
// --------------------------------------
async function feedbackWithGpt4o(body) {
  const {
    userAnswers,
    correctAnswer,
    generalFeedback,
    questionName,
    questionText,
    questionType,
    additionalContext,
    score,
    maxScore,
    isCorrect,
  } = body;

  const userInput =
    typeof userAnswers === "object"
      ? Object.values(userAnswers).join(", ")
      : String(userAnswers);

  const rightSolution =
    correctAnswer || generalFeedback || "No solution provided";
  const question = questionText || questionName || "Question not provided";

  const contextInfo = `
**Question Type:** ${questionType || "Unknown"}
**Additional Context:** ${additionalContext || "None"}
**General System Feedback:** ${generalFeedback || "None"}`;

  const message = `Analyze this specific mathematical problem and provide targeted educational feedback:

**Question:** ${question}
${contextInfo}

**Student's Answer:** ${userInput}
**Expected Solution:** ${rightSolution}
**Performance:** ${score}/${maxScore} (${isCorrect ? "Correct" : "Incorrect"})

${
  isCorrect
    ? "The student answered correctly. Explain their mathematical reasoning, show alternative solution methods for this specific problem type, and suggest related concepts they could explore."
    : "The student answered incorrectly. Provide a complete step-by-step solution for this specific problem, identify what went wrong in their approach, explain the key mathematical concepts involved, and give targeted practice advice."
}

Focus on the specific mathematical content and problem-solving techniques relevant to this exact question.`;

  const response = await fetch("https://api.openai.com/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${process.env.OPENAI_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: "gpt-4o-mini",
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: message },
      ],
      max_tokens: 800,
      temperature: 0.5,
    }),
    timeout: 30000,
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `OpenAI API error: ${response.status} ${response.statusText} - ${errorText}`
    );
  }

  const aiData = await response.json();
  let aiResponse = aiData.choices[0].message.content.trim();

  if (aiData.choices[0].finish_reason === "length") {
    aiResponse += "\n\n[Response truncated due to token limit.]";
  }

  return aiResponse;
}

// --------------------------------------
// 🤖 Gemini Feedback Function
// --------------------------------------
async function feedbackWithGemini(body) {
  const API_KEY = process.env.GEMINI_API_KEY;
  if (!API_KEY) throw new Error("Missing GEMINI_API_KEY");

  // Gemini endpoint (Generative Language API)
  const endpoint =
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=" +
    API_KEY;

  const textPrompt = `
${systemPrompt}

Now analyze the following question and provide feedback in the same structured style:

Question: ${body.questionText || body.questionName}
Student's Answer: ${body.userAnswers}
Expected Solution: ${body.correctAnswer || body.generalFeedback}
Performance: ${body.score}/${body.maxScore} (${
    body.isCorrect ? "Correct" : "Incorrect"
  })`;

  const geminiBody = {
    contents: [
      {
        role: "user",
        parts: [{ text: textPrompt }],
      },
    ],
  };

  const response = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(geminiBody),
  });

  if (!response.ok) {
    const errText = await response.text();
    throw new Error(
      `Gemini API error: ${response.status} ${response.statusText} - ${errText}`
    );
  }

  const data = await response.json();
  const text =
    data?.candidates?.[0]?.content?.parts?.[0]?.text ||
    "Gemini returned no response.";
  return text.trim();
}

// --------------------------------------
// 🤖 DeepSeek Feedback Function
// --------------------------------------
async function feedbackWithDeepSeek(body) {
  const API_KEY = process.env.DEEPSEEK_API_KEY;
  if (!API_KEY) throw new Error("Missing DEEPSEEK_API_KEY");

  const endpoint = "https://api.deepseek.com/v1/chat/completions";

  const message = `
${systemPrompt}

Analyze and give a short pedagogical explanation for the problem:

Question: ${body.questionText || body.questionName}
Student's Answer: ${body.userAnswers}
Expected Solution: ${body.correctAnswer || body.generalFeedback}
Performance: ${body.score}/${body.maxScore} (${
    body.isCorrect ? "Correct" : "Incorrect"
  })
`;

  const response = await fetch(endpoint, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: "deepseek-chat",
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: message },
      ],
      temperature: 0.5,
      max_tokens: 800,
    }),
  });

  if (!response.ok) {
    const errText = await response.text();
    throw new Error(
      `DeepSeek API error: ${response.status} ${response.statusText} - ${errText}`
    );
  }

  const data = await response.json();
  const reply =
    data?.choices?.[0]?.message?.content || "DeepSeek returned no feedback.";
  return reply.trim();
}

// --------------------------------------
// 🧠 Dispatcher: Get feedback from selected engine
// --------------------------------------
export async function getFeedback(body, engine = "gpt4o") {
  const cacheKey = makeCacheKey(body, engine);
  const cached = aiCache.get(cacheKey);

  if (cached) {
    console.log("✅ AI Cache hit:", engine);
    return cached;
  }

  console.log(`⚙️ Generating feedback using ${engine.toUpperCase()}...`);
  let feedback;

  try {
    if (engine === "gpt4o") {
      feedback = await feedbackWithGpt4o(body);
    } else if (engine === "gemini") {
      feedback = await feedbackWithGemini(body);
    } else if (engine === "deepseek") {
      feedback = await feedbackWithDeepSeek(body);
    } else {
      throw new Error(`Unsupported AI engine: ${engine}`);
    }

    // Cache response
    aiCache.set(cacheKey, feedback);
    return feedback;
  } catch (err) {
    console.error(`❌ ${engine.toUpperCase()} error:`, err.message);

    // Fallback text
    const fallback = body.isCorrect
      ? "Good work! Your answer is correct. Try applying the same logic to more problems."
      : "This answer needs improvement. Review your reasoning and focus on the key mathematical concepts involved.";

    return fallback;
  }
}
