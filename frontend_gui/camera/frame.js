async function faceKeyImage(file) {
  if (!file || file.size > 16 * 1024 * 1024) throw Error("Choose an image smaller than 16 MB.");
  const url = URL.createObjectURL(file);
  try {
    const img = new Image(); img.src = url; await img.decode();
    return faceKeyFrame(img, img.naturalWidth, img.naturalHeight);
  } finally { URL.revokeObjectURL(url); }
}
function faceKeyFrame(source, width, height) {
  if (!width || !height) throw Error("The camera is warming up. Try again.");
  const canvas = document.createElement("canvas"), scale = Math.min(1, 1024 / Math.max(width,height));
  canvas.width = Math.max(1,Math.round(width*scale)); canvas.height = Math.max(1,Math.round(height*scale));
  canvas.getContext("2d").drawImage(source,0,0,canvas.width,canvas.height);
  return canvas.toDataURL("image/jpeg",.86);
}
