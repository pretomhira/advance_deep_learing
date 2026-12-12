import torch
from torch import nn, einsum
import torch.nn.functional as F

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

# ViT
def pair(t):
    return t if isinstance(t, tuple) else (t, t)

# ViT & CrossViT
# PreNorm class for layer normalization before passing the input to another function (fn)
class PreNorm(nn.Module):    
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

# ViT & CrossViT
# FeedForward class for a feed forward neural network consisting of 2 linear layers, 
# where the first has a GELU activation followed by dropout, then the next linear layer
# followed again by dropout
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)


# ResNet18 from the previous task with a Vision Transformer

# ViT & CrossViT
# Attention class for multi-head self-attention mechanism with softmax and dropout
class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        self.heads = heads
        inner_dim = heads * dim_head
        # Dividing by sqrt(dim_head) keeps attention scores from growing too large.
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        # Each token produces a query (what it needs), a key (what it matches),
        # and a value (the information it can contribute).
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )




# we had to complete attention mechanism for vision transformer model

    # Self-attention is a mechanism that allows each image patch to look at
    # other patches from the same image and use information from them.
    # This helps the model understand relationships between different
    # parts of the image.


    class Attention(nn.Module):
        # We define our multi-head attention module.
        def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
            super().__init__()

            self.heads = heads
            # Store the number of attention heads.
            # In our model, we have 8 heads.
            # (Each head looks at relationships between image patches.
            # Different heads can focus on different relationships.
            # This helps the model understand the image better.)

            inner_dim = heads * dim_head
            # Calculate the total dimension of all heads.
            # the total number of features used by all heads.
            # (Each of our 8 heads uses 64 features.
            # Since we have 8 heads, we need 512 features in total.

            self.scale = dim_head ** -0.5
            # before using softmax we have to alculate the scaling factor
            # (It is a number used to make attention scores smaller.
            # We divide the scores by the square root of 64.
            # This is the same as multiplying them by 1/8. (one eighth)
            # We do this because large scores can make softmax
            # too sensitive to small differences.)

            self.attend = nn.Softmax(dim=-1)
            # Define the softmax function.
            # (Later, we use softmax to convert attention scores
            # into attention weights.
            # These weights tell us how much attention each token
            # should pay to other tokens.
            # Before dropout, the weights add up to 1.)

            self.dropout = nn.Dropout(dropout)
            # Define dropout for the attention weights.
            # (During training, dropout randomly sets some
            # attention weights to zero.
            # In our model, the dropout probability is 10%.
            # This helps reduce overfitting.)

            self.to_q = nn.Linear(dim, inner_dim, bias=False)
            # Define a linear layer to create Query (Q).
            # (Each input token has 64 features.
            # This layer transforms them into 512 features,
            # which are later divided between 8 attention heads.
            # Query represents what information a token
            # is looking for.)

            self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
            # Define a linear layer to create Key (K) and Value (V).
            # (This layer transforms 64 features into 1024 features.
            # We need 1024 because we generate both K and V:
            # 512 features for K and 512 features for V.
            # Later, we split them into two separate tensors.
            #
            # Key helps determine which tokens are relevant.
            # Value contains the information that a token provides.)

            self.to_out = nn.Sequential(
                # Define the final output projection.

                nn.Linear(inner_dim, dim),
                # Transform the combined attention output
                # from 512 features back to 64 features.
                # (After attention, we combine the results
                # from all 8 heads.
                # We return to 64 features so the output has
                # the same dimension as the input tokens.)

                nn.Dropout(dropout)
                # Apply dropout to the final output.
                # (This helps reduce overfitting during training.)
            )

# Q K V - 3 copies of the same token,
    # Query (Q) represents what a token is looking for.
    # Key (K) helps us find relevant tokens.
    # Value (V) contains the information from each token.

    # We compare Query with Keys to calculate attention scores.
    # Then we use the attention weights to combine Values.


    # The forward method defines how the input data passes
    # through the model and how the output is calculated.
    def forward(self, x, context=None, kv_include_self=False):
        # Define the forward pass of our attention mechanism.
        # (x contains the input tokens.
        # In our ViT, we have 17 tokens:
        # 16 image patches and one CLS token.
        # Each token has 64 features.)

        b, n, _, h = *x.shape, self.heads
        #First, we get the batch size and the number of tokens from the input shape.
        # We also get the number of attention heads, which is eight.
        #
        # Get the batch size, number of tokens, and number of heads.
        # (b is the number of images in a batch.
        # n is the number of tokens.
        # h is the number of attention heads, which is 8.
        # The underscore represents the embedding dimension,
        # which is 64 in our model.)

        if context is None:
            context = x
        # If no separate context is provided, use x as the context.
        # (This is self-attention: Query, Key, and Value
        # are created from the same input tokens.)

        if kv_include_self:
            context = torch.cat((x, context), dim=1)
        # If this option is enabled, add x to the context.
        # (This is useful for cross-attention, where the CLS token
        # can also be included among the Key and Value tokens.
        # In our standard ViT, this option is False.)


     # TUTAJ!!!!!!!!!!!!!!!!!!!!
        q = self.to_q(x)
        # First, we create Query using a linear layer.
        # (We transform each token from 64 to 512 features.
        # Query represents what information a token is looking for.)
        # (A linear layer transforms input features into new features
        # using weights learned during training.

        k, v = self.to_kv(context).chunk(2, dim=-1)
        # Next, we create Key and Value.
        # (We use one linear layer to generate both representations.
        # It produces 1024 features, and then we split them
        # into two parts: 512 for Key and 512 for Value.)

        q, k, v = map(
            lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h),
            (q, k, v),
        )
        # Separate Query, Key, and Value into 8 attention heads.
        # (Before this operation, each token has 512 features.
        # We split them into 8 groups of 64 features.
        # Each attention head can now process its own Q, K, and V.
        #
        # Before: [batch, tokens, 512]
        # After:  [batch, 8, tokens, 64])

        scores = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        # Calculate attention scores by comparing Query with Key.
        # (For each token, we calculate how strongly it is related
        # to every other token.
        # We do this separately for each attention head.
        # Then we multiply the scores by our scaling factor,
        # which is 1/8, to keep the values smaller.
        #
        # In our ViT, the scores have shape:
        # [batch, 8, 17, 17])

        attention = self.dropout(self.attend(scores))
        # Convert attention scores into weights using softmax.
        # Then apply dropout.
        # (Softmax tells us how much attention each token
        # should pay to other tokens.
        # Higher scores receive higher weights.
        # Before dropout, the weights add up to 1.
        # Dropout randomly sets some weights to zero
        # during training to help reduce overfitting.)

        out = einsum('b h i j, b h j d -> b h i d', attention, v)
        # Use attention weights to combine Value vectors.
        # (Tokens with higher attention weights contribute
        # more information to the output.
        # This allows each token to receive information
        # from other tokens.
        #
        # The result has shape:
        # [batch, 8, 17, 64])

        out = rearrange(out, 'b h n d -> b n (h d)')
        # Combine the outputs of all 8 attention heads.
        # (Each head produces 64 features per token.
        # We combine them into 512 features.
        #
        # Before: [batch, 8, 17, 64]
        # After:  [batch, 17, 512])

        out = self.to_out(out)
        # Apply the final output projection.
        # (The linear layer transforms 512 features back to 64.
        # It also applies dropout.
        # This gives us the original embedding dimension.
        #
        # Output shape: [batch, 17, 64])

        return out
        # Return the updated token representations.
        # (The number of tokens and their embedding dimension
        # stay the same, but the token features now contain
        # information gathered from other tokens.)













# ViT & CrossViT
class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout = dropout))
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x

# CrossViT
# projecting CLS tokens, in the case that small and large patch tokens have different dimensions
class ProjectInOut(nn.Module):
    """
    Adapter class that embeds a callable (layer) and handles mismatching dimensions
    """
    def __init__(self, dim_outer, dim_inner, fn):
        """
        Args:
            dim_outer (int): Input (and output) dimension.
            dim_inner (int): Intermediate dimension (expected by fn).
            fn (callable): A callable object (like a layer).
        """
        super().__init__()
        self.fn = fn
        need_projection = dim_outer != dim_inner
        self.project_in = nn.Linear(dim_outer, dim_inner) if need_projection else nn.Identity()
        self.project_out = nn.Linear(dim_inner, dim_outer) if need_projection else nn.Identity()

    def forward(self, x, *args, **kwargs):
        """
        Args:
            *args, **kwargs: to be passed on to fn

        Notes:
            - after calling fn, the tensor has to be projected back into it's original shape   
            - fn(W_in) * W_out
        """
        x = self.project_in(x)
        x = self.fn(x, *args, **kwargs)
        x = self.project_out(x)
        return x

# CrossViT
# cross attention transformer
class CrossTransformer(nn.Module):
    # This is a special transformer block
    def __init__(self, sm_dim, lg_dim, depth, heads, dim_head, dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        # Each layer exchanges information in both directions. There is no FFN.
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                # Small class token reads large patch embeddings.
                ProjectInOut(sm_dim, lg_dim, PreNorm(
                    lg_dim, Attention(lg_dim, heads=heads,
                                      dim_head=dim_head, dropout=dropout))),
                # Large class token reads small patch embeddings.
                ProjectInOut(lg_dim, sm_dim, PreNorm(
                    sm_dim, Attention(sm_dim, heads=heads,
                                      dim_head=dim_head, dropout=dropout))),
            ]))

    def forward(self, sm_tokens, lg_tokens):
        (sm_cls, sm_patch_tokens), (lg_cls, lg_patch_tokens) = map(lambda t: (t[:, :1], t[:, 1:]), (sm_tokens, lg_tokens))

        for sm_attend_lg, lg_attend_sm in self.layers:
            # Include the projected class token itself among the keys/values.
            sm_cls = sm_cls + sm_attend_lg(
                sm_cls, context=lg_patch_tokens, kv_include_self=True)
            lg_cls = lg_cls + lg_attend_sm(
                lg_cls, context=sm_patch_tokens, kv_include_self=True)

        # Only class tokens change here; preserve each branch's patch tokens.
        sm_tokens = torch.cat((sm_cls, sm_patch_tokens), dim=1)
        lg_tokens = torch.cat((lg_cls, lg_patch_tokens), dim=1)
        return sm_tokens, lg_tokens

# CrossViT
# multi-scale encoder
class MultiScaleEncoder(nn.Module):
    def __init__(
        self,
        *,
        depth,
        sm_dim,
        lg_dim,
        sm_enc_params,
        lg_enc_params,
        cross_attn_heads,
        cross_attn_depth,
        cross_attn_dim_head = 64,
        dropout = 0.
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Transformer(dim=sm_dim, dropout=dropout, **sm_enc_params),
                Transformer(dim=lg_dim, dropout=dropout, **lg_enc_params),
                CrossTransformer(
                    sm_dim=sm_dim,
                    lg_dim=lg_dim,
                    depth=cross_attn_depth,
                    heads=cross_attn_heads,
                    dim_head=cross_attn_dim_head,
                    dropout=dropout,
                ),
            ]))

    def forward(self, sm_tokens, lg_tokens):
        for sm_encoder, lg_encoder, cross_encoder in self.layers:
            # First learn relationships within each branch independently.
            sm_tokens = sm_encoder(sm_tokens)
            lg_tokens = lg_encoder(lg_tokens)
            # Then exchange information between the two scales.
            sm_tokens, lg_tokens = cross_encoder(sm_tokens, lg_tokens)
        return sm_tokens, lg_tokens

# CrossViT (could actually also be used in ViT)
# helper function that makes the embedding from patches
# have a look at the image embedding in ViT
class ImageEmbedder(nn.Module):
    def __init__(
        self,
        *,
        dim,
        image_size,
        patch_size,
        dropout = 0.
    ):
        super().__init__()
        assert image_size % patch_size == 0, 'Image dimensions must be divisible by the patch size.'
        num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size ** 2

        # create layer that re-arranges the image patches
        # and embeds them with layer norm + linear projection + layer norm
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)',
                      p1=patch_size, p2=patch_size),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )
        # One learned position per patch plus one for the class token.
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        # One learned class token per branch, shared across images.
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, img):
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embedding[:, :(n + 1)]
        return self.dropout(x)


# normal ViT
class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool = 'cls', channels = 3, dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        # initialize patch embedding
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        # create transformer blocks
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()

        # create mlp head (layer norm + linear layer)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, img):
        # patch embedding
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        # concat class token
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b = b)
        x = torch.cat((cls_tokens, x), dim=1)
        # add positional embedding
        x += self.pos_embedding[:, :(n + 1)]
        # apply dropout
        x = self.dropout(x)

        # forward through the transformer blocks
        x = self.transformer(x)

        # decide if x is the mean of the embedding 
        # or the class token
        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]

        # transfer via an identity layer the cls tokens or the mean
        # to a latent space, which can then be used as input
        # to the mlp head
        x = self.to_latent(x)
        return self.mlp_head(x)


# CrossViT
class CrossViT(nn.Module):
    def __init__(
        self,
        *,
        image_size,
        num_classes,
        sm_dim,
        lg_dim,
        sm_patch_size = 12,
        sm_enc_depth = 1,
        sm_enc_heads = 8,
        sm_enc_mlp_dim = 2048,
        sm_enc_dim_head = 64,
        lg_patch_size = 16,
        lg_enc_depth = 4,
        lg_enc_heads = 8,
        lg_enc_mlp_dim = 2048,
        lg_enc_dim_head = 64,
        cross_attn_depth = 2,
        cross_attn_heads = 8,
        cross_attn_dim_head = 64,
        depth = 3,
        dropout = 0.1,
        emb_dropout = 0.1
    ):
        super().__init__()
        # create ImageEmbedder for small and large patches
        self.sm_image_embedder = ImageEmbedder(
            dim=sm_dim, image_size=image_size,
            patch_size=sm_patch_size, dropout=emb_dropout)
        self.lg_image_embedder = ImageEmbedder(
            dim=lg_dim, image_size=image_size,
            patch_size=lg_patch_size, dropout=emb_dropout)

        # create MultiScaleEncoder
        self.multi_scale_encoder = MultiScaleEncoder(
            depth = depth,
            sm_dim = sm_dim,
            lg_dim = lg_dim,
            cross_attn_heads = cross_attn_heads,
            cross_attn_dim_head = cross_attn_dim_head,
            cross_attn_depth = cross_attn_depth,
            sm_enc_params = dict(
                depth = sm_enc_depth,
                heads = sm_enc_heads,
                mlp_dim = sm_enc_mlp_dim,
                dim_head = sm_enc_dim_head
            ),
            lg_enc_params = dict(
                depth = lg_enc_depth,
                heads = lg_enc_heads,
                mlp_dim = lg_enc_mlp_dim,
                dim_head = lg_enc_dim_head
            ),
            dropout = dropout
        )

        # create mlp heads for small and large patches
        self.sm_mlp_head = nn.Sequential(nn.LayerNorm(sm_dim), nn.Linear(sm_dim, num_classes))
        self.lg_mlp_head = nn.Sequential(nn.LayerNorm(lg_dim), nn.Linear(lg_dim, num_classes))

    def forward(self, img):
        # apply image embedders
        sm_tokens = self.sm_image_embedder(img)
        lg_tokens = self.lg_image_embedder(img)

        # and the multi-scale encoder
        sm_tokens, lg_tokens = self.multi_scale_encoder(sm_tokens, lg_tokens)

        # call the mlp heads w. the class tokens 
        sm_logits = self.sm_mlp_head(sm_tokens[:, 0])
        lg_logits = self.lg_mlp_head(lg_tokens[:, 0])
        
        return sm_logits + lg_logits


if __name__ == "__main__":
    x = torch.randn(16, 3, 32, 32)
    vit = ViT(image_size = 32, patch_size = 8, num_classes = 10, dim = 64, depth = 2, heads = 8, mlp_dim = 128, dropout = 0.1, emb_dropout = 0.1)
    cvit = CrossViT(image_size = 32, num_classes = 10, sm_dim = 64, lg_dim = 128, sm_patch_size = 8,
                    sm_enc_depth = 2, sm_enc_heads = 8, sm_enc_mlp_dim = 128, sm_enc_dim_head = 64,
                    lg_patch_size = 16, lg_enc_depth = 2, lg_enc_heads = 8, lg_enc_mlp_dim = 128,
                    lg_enc_dim_head = 64, cross_attn_depth = 2, cross_attn_heads = 8, cross_attn_dim_head = 64,
                    depth = 3, dropout = 0.1, emb_dropout = 0.1)
    print(vit(x).shape)
    print(cvit(x).shape)
