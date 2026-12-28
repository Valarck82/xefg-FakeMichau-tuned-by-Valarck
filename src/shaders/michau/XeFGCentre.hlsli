// The middle of the screen for Cleaner UI, where the game gives an image without interface: crosshairs and hit markers. They come and
// go and change from frame to frame, too fast for what is learned from the frames alone (XeFGStillUi.hlsl). A square of it, behind the
// panels' planes in Cleaner UI's buffer: a word for each tile of 8x8 pixels, how many of them have interface in either of the two
// real frames, then the previous frame's and the next one's pixels without interface, 10 bits a channel
//
// The shader declares size before it, Cleaner UI's buffer as still, and the square as centreFrom and centreSide

static const float Apart = 6.0 / 255.0; // from the image without interface, from which on there is some

uint TilesAt()
{
	return ((size.x + 15) >> 4) * ((size.y + 15) >> 4) * 20 + ((size.x + 3) >> 2) * ((size.y + 3) >> 2) * 8;
}
uint BareAt(uint frame) { return TilesAt() + (centreSide >> 3) * (centreSide >> 3) + frame * centreSide * centreSide; }

float3 Unpacked10(uint word) { return float3(word & 1023, word >> 10 & 1023, word >> 20 & 1023) / 1023.0; }
float Largest(float3 v) { return max(max(v.x, v.y), v.z); }
