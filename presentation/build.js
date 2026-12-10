const pptxgen=require("pptxgenjs");const p=new pptxgen();p.layout="LAYOUT_16x9";p.title="RNN vs LSTM";p.author="Maham";
p.theme={headFontFace:"Calibri",bodyFontFace:"Calibri"};
const BG="0F172A",FG="F1F5F9",MU="94A3B8",OR="F59E0B",BL="60A5FA",R="../results/";
function S(title,n){const s=p.addSlide();s.background={color:BG};s.addText(title,{x:.5,y:.3,w:9,h:.7,fontSize:28,bold:true,color:FG,isTextBox:true,margin:0});
 s.addText(`RNN vs LSTM · Deep Learning Part B · ${n}`,{x:.5,y:5.2,w:9,h:.3,fontSize:10,color:MU,isTextBox:true,margin:0});return s}
const T=(s,t,o)=>s.addText(t,Object.assign({isTextBox:true,color:FG,fontSize:16,margin:0,valign:"top"},o));
let s=p.addSlide();s.background={color:BG};
T(s,"RNN vs LSTM",{x:.6,y:1.4,w:8.8,h:1,fontSize:48,bold:true});T(s,"Forecasting daily minimum temperature with recurrent networks",{x:.6,y:2.5,w:8.8,h:.6,fontSize:20,color:OR});
T(s,"Deep Learning 6A & 6B · Assignment 3 · Project Part B\nMaham",{x:.6,y:3.5,w:8.8,h:.8,fontSize:14,color:MU});
s=S("Problem",2);T(s,[{text:"Recurrent nets read sequences step by step with a hidden state",options:{bullet:true,breakLine:true}},{text:"Basic RNN: simple, but gradients vanish over long spans",options:{bullet:true,breakLine:true}},{text:"LSTM: gated memory cell built to remember longer",options:{bullet:true,breakLine:true}},{text:"Question: does the LSTM actually win on a real dataset?",options:{bullet:true,bold:true,color:OR}}],{x:.5,y:1.3,w:9,h:3,fontSize:20,paraSpaceAfter:14});
s=S("Dataset",3);T(s,[{text:"Daily minimum temperature, Melbourne 1981–1990",options:{bullet:true,breakLine:true}},{text:"3,650 days (secondary dataset)",options:{bullet:true,breakLine:true}},{text:"Input: last 30 days → predict tomorrow",options:{bullet:true,breakLine:true}},{text:"Chronological split 70 / 15 / 15",options:{bullet:true,breakLine:true}},{text:"Min-max scaling fitted on training data only",options:{bullet:true}}],{x:.5,y:1.3,w:9,h:3,fontSize:20,paraSpaceAfter:12});
s=S("Models (same setup for both)",4);
[["Basic RNN",OR,"SimpleRNN(32) → Dense(1)\n1,121 parameters\nh = tanh(Wx·x + Wh·h + b)",.5],["LSTM",BL,"LSTM(32) → Dense(1)\n4,385 parameters\ninput, forget, output gates + memory cell",5.1]].forEach(([n,c,t,x])=>{s.addShape(p.ShapeType.rect,{x,y:1.3,w:4.4,h:2.3,fill:{color:"1E293B"},line:{color:c,width:2}});T(s,n,{x:x+.25,y:1.45,w:4,h:.5,fontSize:22,bold:true,color:c});T(s,t,{x:x+.25,y:2.1,w:3.9,h:1.4,fontSize:15,paraSpaceAfter:6})});
T(s,"Adam (lr 1e-3) · MSE · batch 64 · early stopping · same data, split and seed",{x:.5,y:3.95,w:9,h:.5,fontSize:15,color:MU});
s=S("Results: test set, window = 30",5);
const H=o=>({bold:true,color:FG,fill:{color:"334155"},...o}),c=(t,o={})=>({text:t,options:{color:FG,fill:{color:"1E293B"},...o}});
s.addTable([[{text:"Model",options:H()},{text:"MAE °C",options:H()},{text:"RMSE °C",options:H()},{text:"R²",options:H()},{text:"Params",options:H()},{text:"Train",options:H()}],
[c("Naive (tomorrow = today)"),c("2.038"),c("2.574"),c("0.564"),c("–"),c("–")],[c("Basic RNN",{color:OR,bold:true}),c("1.812"),c("2.308"),c("0.650"),c("1,121"),c("5.7 s")],[c("LSTM",{color:BL,bold:true}),c("1.825"),c("2.370"),c("0.630"),c("4,385"),c("8.0 s")]],{x:.5,y:1.3,w:9,colW:[3.2,1.1,1.2,1,1.2,1.3],fontSize:15,border:{type:"solid",color:"475569",pt:1},rowH:.5});
T(s,"Both beat the baseline by ~11%. In this single run they are practically tied.",{x:.5,y:3.7,w:9,h:.6,fontSize:18,color:OR});
s=S("Does a longer window help the LSTM?",6);s.addImage({path:R+"comparison.png",x:.4,y:1.1,w:5.6,h:2.27});
T(s,[{text:"Mean ± std over 3 seeds",options:{breakLine:true,color:MU}},{text:"L=7: RNN better (1.754 vs 1.773)",options:{breakLine:true}},{text:"L=30: LSTM 1.746 vs RNN 1.777",options:{breakLine:true}},{text:"L=90: LSTM 1.729 vs RNN 1.752",options:{breakLine:true}},{text:"LSTM: lower variance, ~2x slower at L=90",options:{color:OR}}],{x:6.2,y:1.2,w:3.4,h:3,fontSize:14,paraSpaceAfter:8});
T(s,"Gaps are small (≤ 0.03 °C): a short-memory task gives the LSTM little to exploit.",{x:.5,y:3.7,w:9,h:.6,fontSize:16,color:MU});
s=S("Predictions vs actual (last 120 test days)",7);s.addImage({path:R+"predictions.png",x:1.1,y:1.1,w:7.8,h:3.47});
s=S("Live demo & conclusion",8);T(s,[{text:"Vercel demo runs both networks in the browser with the trained weights",options:{bullet:true,breakLine:true}},{text:"LSTM: small, more stable gain on long windows, ~4x parameters",options:{bullet:true,breakLine:true}},{text:"For short-memory tasks the basic RNN is competitive and cheaper",options:{bullet:true,breakLine:true}},{text:"GitHub · Report · Video links on the site",options:{bullet:true,bold:true,color:OR}}],{x:.5,y:1.3,w:9,h:3,fontSize:20,paraSpaceAfter:14});
p.writeFile({fileName:"RNN_vs_LSTM.pptx"}).then(()=>console.log("ok"));
