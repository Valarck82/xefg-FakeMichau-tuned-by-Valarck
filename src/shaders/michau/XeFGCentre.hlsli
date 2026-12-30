// The middle of the screen for Cleaner UI, where the game gives an image without interface: crosshairs and hit markers. They come and
// go and change from frame to frame, too fast for what is learned from the frames alone (XeFGStillUi.hlsl). A square of it, behind the
// panels' planes in Cleaner UI's buffer: a word for each tile of 8x8 pixels, how many of them have interface in either of the two
// real frames, then the previous frame's and the next one's pixels without interface, 10 bits a channel
//
// Interface that crosses the middle, as a marker over something in the scene, moves from one frame to the other: both of them over
// each other would show it twice. Crosshairs and hit markers are around the screen's middle instead, turned by 180 degrees they are
// there again. What neither is nor stays in its place has Moves, and is left to the blend before. For that two more planes behind the
// images: which pixels have interface, 64 bits for each frame, and what the tile's have in all, in both frames and turned, 8 bits each
//
// The shader declares size before it, Cleaner UI's buffer as still, and the square as centreFrom and centreSide

static const float Apart = 6.0 / 255.0; // from the image without interface, from which on there is some
static const uint Count = 127, Moves = 1 << 12; // of a tile's word: how many pixels, and whether it moves

uint TilesAt()
{
	return ((size.x + 15) >> 4) * ((size.y + 15) >> 4) * 20 + ((size.x + 3) >> 2) * ((size.y + 3) >> 2) * 8;
}
uint BareAt(uint frame) { return TilesAt() + (centreSide >> 3) * (centreSide >> 3) + frame * centreSide * centreSide; }
uint MarksAt() { return BareAt(2); }
uint SumsAt() { return MarksAt() + (centreSide >> 3) * (centreSide >> 3) * 4; }

float3 Unpacked10(uint word) { return float3(word & 1023, word >> 10 & 1023, word >> 20 & 1023) / 1023.0; }
float Largest(float3 v) { return max(max(v.x, v.y), v.z); }
